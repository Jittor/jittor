"""torch.compile(mode="reduce-overhead") replays the module's captured graph.

PyTorch's answer to per-call host overhead is to record a step once and replay
it, and ``reduce-overhead`` is how a user opts into that. Jittor maps it onto
`jittor._runtime.graph_replay`: an SD1.5 sampling loop with the UNet compiled
this way went 1030 -> 487 ms against PyTorch's 438. What has to hold is the
answer -- for every new input, whatever structure the module returns -- and
everything a caller does with a compiled module besides calling it.
"""

import dataclasses
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import jittor as jt
from _helpers import capability as _test_capability


@dataclasses.dataclass
class _Output:
    sample: object = None


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(8, 16)
        self.l2 = nn.Linear(16, 8)

    def forward(self, x, timestep, *, context=None):
        # The diffusers timestep path: a host 0-d tensor moved to the device
        # inside the module, which a device recording copies on every launch.
        t = timestep[None].to(x.device).expand(x.shape[0]).to(x.dtype)
        h = torch.relu(self.l1(x) + context)
        y = self.l2(h) * t[:, None]
        return {"out": _Output(sample=y), "both": (h, torch.cat([y, y], 1))}


class _Case:
    def test_dense_concat_replays_two_pitched_inputs(self):
        from jittor._runtime.step_capture import tracing

        for dim, left_shape, right_shape in (
                (1, (3, 5, 16), (3, 7, 16)),
                (-1, (3, 5, 13), (3, 5, 5))):
            with self.subTest(dim=dim), torch.no_grad(), jt.flag_scope(backend_fallback="error"):
                left = np.arange(np.prod(left_shape), dtype=np.int32).reshape(left_shape)
                right = np.arange(np.prod(right_shape), dtype=np.int32).reshape(right_shape)

                def concatenate(x, y):
                    output = torch.cat((x, y), dim)
                    if x.device.type == "cuda" and tracing():
                        self.assertIn(output._producer_name(), ("code", "fast_cat2"))
                    return output

                run = torch.compile(concatenate, mode="reduce-overhead")
                for offset in range(7):
                    actual = run(torch.tensor(left + offset, device=self.device),
                                 torch.tensor(right - offset, device=self.device))
                    self.assertEqual(actual.device.type, self.device)
                    np.testing.assert_array_equal(actual.cpu().numpy(),
                                                  np.concatenate((left + offset, right - offset), dim))
                if self.device == "cuda":
                    self.assertGreater(run.stats["graph"], 0, run.graph_refused)

    """The tests, run once per device by the classes below."""

    device = "cpu"

    def setUp(self):
        torch.manual_seed(0)
        self.model = _Net().to(self.device).eval()
        self.compiled = torch.compile(self.model, mode="reduce-overhead")
        self.context = torch.randn(1, 16, device=self.device)

    def _feeds(self, n=8):
        rng = np.random.RandomState(1)
        return [(torch.tensor(rng.randn(4, 8).astype("float32"), device=self.device),
                 torch.tensor(1000 - 50 * i)) for i in range(n)]

    def _eager(self, x, t):
        flag = jt.flags.auto_graph_replay
        jt.flags.auto_graph_replay = 0
        try:
            with torch.no_grad():
                out = self.model(x, t, context=self.context)
            return out["out"].sample.cpu().numpy(), out["both"][1].cpu().numpy()
        finally:
            jt.flags.auto_graph_replay = flag

    def test_every_call_answers_for_its_own_input(self):
        feeds = self._feeds()
        expected = [self._eager(x, t) for x, t in feeds]
        with torch.no_grad():
            # No read between calls: the host runs ahead of the device, which
            # is when a recording that reuses a buffer too early goes wrong.
            results = [self.compiled(x, t, context=self.context) for x, t in feeds]
        jt.gc()
        for got, (want_y, want_cat) in zip(results, expected):
            self.assertIsInstance(got["out"], _Output)
            self.assertIsInstance(got["out"].sample, torch.Tensor)
            self.assertEqual(str(got["out"].sample.device), str(feeds[0][0].device))
            np.testing.assert_allclose(got["out"].sample.cpu().numpy(), want_y,
                                       rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(got["both"][1].cpu().numpy(), want_cat,
                                       rtol=1e-5, atol=1e-5)
        replay = self.compiled._replay
        self.assertIsNone(replay.refused)
        self.assertEqual(replay.stats["captured"], 1)
        self.assertEqual(replay.stats["replayed"], len(feeds))

    def test_compiling_takes_the_module_from_the_automatic_policy(self):
        # Run as written first, the module was captured by the automatic
        # policy; compiled, that capture would be a second one, never used.
        model = _Net().to(self.device).eval()
        x, t = self._feeds(1)[0]
        flag = jt.flags.auto_graph_replay
        jt.flags.auto_graph_replay = 1
        try:
            with torch.no_grad():
                for _ in range(4):
                    model(x, t, context=self.context)
            self.assertIsNotNone(model.__dict__["_auto_graph_replay"].replay)
            call = torch.compile(model.__call__, mode="reduce-overhead")
            state = model.__dict__["_auto_graph_replay"]
            self.assertTrue(state.give_up)
            self.assertIsNone(state.replay)
            with torch.no_grad():
                got = [call(x, t, context=self.context)["out"].sample.cpu().numpy()
                       for _ in range(3)]
            jt.flags.auto_graph_replay = 0
            with torch.no_grad():
                want = model(x, t, context=self.context)["out"].sample.cpu().numpy()
        finally:
            jt.flags.auto_graph_replay = flag
        for g in got:
            np.testing.assert_allclose(g, want, rtol=1e-5, atol=1e-6)

    def test_auto_replay_does_not_reuse_a_peft_adapter_path(self):
        class AdapterModel(nn.Module):
            def __init__(self):
                super().__init__()
                # The same structural markers PeftModel sets before its first
                # forward, without importing PEFT into this runtime test.
                self._peft_config = None
                self.base_model = nn.Linear(2, 2, bias=False)
                self.adapter_enabled = True

            def forward(self, x):
                out = self.base_model(x)
                return out + 1 if self.adapter_enabled else out

        model = AdapterModel().to(self.device).eval()
        x = torch.ones(1, 2, device=self.device)
        flag = jt.flags.auto_graph_replay
        jt.flags.auto_graph_replay = 1
        try:
            with torch.no_grad():
                for _ in range(3):
                    enabled = model(x).detach().cpu().numpy()
                model.adapter_enabled = False
                disabled = model(x).detach().cpu().numpy()
            np.testing.assert_allclose(enabled - disabled, np.ones_like(enabled), rtol=0, atol=0)
            self.assertNotIn("_auto_graph_replay", model.__dict__)
        finally:
            jt.flags.auto_graph_replay = flag

    def test_a_call_that_records_gradients_runs_the_module(self):
        x = torch.randn(4, 8, device=self.device, requires_grad=True)
        t = torch.tensor(3)
        self.compiled(x, t, context=self.context)["out"].sample.sum().backward()
        want = x.detach().clone().requires_grad_(True)
        self.model(want, t, context=self.context)["out"].sample.sum().backward()
        np.testing.assert_allclose(x.grad.cpu().numpy(), want.grad.cpu().numpy(),
                                   rtol=1e-5, atol=1e-6)
        self.assertEqual(self.compiled._replay.stats["replayed"], 0)

    def test_it_stands_in_for_the_module(self):
        from torch._dynamo.eval_frame import OptimizedModule
        self.assertIsInstance(self.compiled, OptimizedModule)
        self.assertIsInstance(self.compiled, nn.Module)
        self.assertIs(self.compiled._orig_mod, self.model)
        self.assertIs(self.compiled.l1, self.model.l1)
        self.assertEqual(sorted(self.compiled.state_dict()),
                         sorted("_orig_mod." + k for k in self.model.state_dict()))
        # Compiling twice does not stack wrappers.
        self.assertIs(torch.compile(self.compiled, mode="reduce-overhead"), self.compiled)

    def test_other_modes_and_callables_run_as_written(self):
        self.assertIs(torch.compile(self.model), self.model)
        self.assertIs(torch.compile(self.model, mode="default"), self.model)
        self.assertIs(torch.compile(mode="max-autotune-no-cudagraphs")(self.model), self.model)
        f = lambda v: v * 2
        self.assertIs(torch.compile(f), f)
        wrapped = torch.compile(mode="reduce-overhead")(self.model)
        self.assertIs(wrapped._orig_mod, self.model)


@unittest.skipIf(not _test_capability.check_accelerator("cuda", backend=jt).enabled,
                 "no usable CUDA in this build")
class TestCompileReplayCuda(_Case, unittest.TestCase):
    def test_readback_replays_nested_calls_with_replaced_tensor_state(self):
        from jittor.compat.torch import nn_frontend

        class State:
            def __init__(self, data):
                self.data = data

        class Child(nn.Module):
            def forward(self, x, state):
                state.data = torch.cat((state.data, x * 2))
                return state, state.data + 1

        child = Child().eval()

        def step(x, gate, state):
            if gate.cpu().numpy().item() > 0:
                x = x + 3
            first_state, first = child(x, state=state)
            second_state, second = child(x, state=state)
            return first_state, second_state, first, second

        compiled = torch.compile(step, mode="reduce-overhead")
        native_call = nn_frontend._NATIVE_CALL
        held = []
        scope = patch("jittor._runtime.module_replay._MIN_HOST_TIME", 0.0)
        with scope, torch.no_grad(), jt.flag_scope(auto_graph_replay=0, backend_fallback="error"):
            state = State(None)
            for i in range(9):
                initial = torch.tensor([float(i)], device="cuda")
                x = torch.tensor([float(i + 1)], device="cuda")
                gate = torch.tensor((-1) ** i, device="cuda")
                if i < 2:
                    state.data = initial
                else:
                    state = State(initial)
                first_state, second_state, first, second = compiled(x, gate, state)
                self.assertIs(first_state, state)
                self.assertIs(second_state, state)
                value = 2 * (i + 1 + (3 if i % 2 == 0 else 0))
                held.append((initial, first, second, state.data, i, value))

            self.assertGreater(compiled.stats["region_graph"], 0)
            self.assertGreater(compiled.stats["graph"], 0)
            calls = []
            handle = child.register_forward_hook(lambda *_: calls.append(1))
            try:
                state = State(x)
                compiled(x, gate, state)
            finally:
                handle.remove()
            self.assertEqual(calls, [1, 1])

        self.assertIs(nn_frontend._NATIVE_CALL, native_call)
        for initial, first, second, final, i, value in held:
            np.testing.assert_array_equal(initial.cpu().numpy(), [i])
            np.testing.assert_array_equal(first.cpu().numpy(), [i + 1, value + 1])
            np.testing.assert_array_equal(second.cpu().numpy(), [i + 1, value + 1, value + 1])
            np.testing.assert_array_equal(final.cpu().numpy(), [i, value, value])

    def test_readback_keeps_in_place_state_updates_eager(self):
        class State:
            def __init__(self, data):
                self.data = data

        class Child(nn.Module):
            def forward(self, x, state):
                state.data.add_(x)
                return state.data

        child = Child().eval()

        def step(x, gate, state):
            if gate.cpu().numpy().item() < 0:
                x = -x
            return child(x, state=state)

        compiled = torch.compile(step, mode="reduce-overhead")
        with torch.no_grad(), jt.flag_scope(auto_graph_replay=0, backend_fallback="error"):
            state = State(None)
            for i in range(6):
                initial = torch.tensor([4.0], device="cuda")
                state.data = initial
                x = torch.tensor([float(i)], device="cuda")
                gate = torch.tensor(1, device="cuda")
                output = compiled(x, gate, state)
                self.assertIs(output, initial)
                np.testing.assert_array_equal(output.cpu().numpy(), [4 + i])
        self.assertEqual(compiled.stats["region_graph"], 0)

    def test_small_computed_host_concat_feeds_a_cuda_graph(self):
        with torch.no_grad(), jt.flag_scope(backend_fallback="error"):
            def apply(x):
                return torch.cat((x + 2, x * 3)).cuda()

            compiled = torch.compile(apply, mode="reduce-overhead")
            saved = []
            for offset in range(6):
                x = torch.tensor([offset, offset + 1], device="cpu")
                out = compiled(x)
                self.assertEqual(out.device.type, "cuda")
                expected = [offset + 2, offset + 3, 3 * offset, 3 * (offset + 1)]
                self.assertEqual(out.tolist(), expected)
                saved.append((out, expected))
            self.assertGreater(compiled.stats["graph"], 0, compiled.graph_refused)
            # Host-prefix staging isolation: earlier returned outputs are not
            # overwritten when subsequent graph replays update the prefix.
            for out, expected in saved:
                self.assertEqual(out.tolist(), expected)

    def test_small_computed_host_concat_view_feeds_a_cuda_graph(self):
        with torch.no_grad(), jt.flag_scope(backend_fallback="error"):
            def apply(x):
                return torch.cat((x + 2, x * 3)).cuda().view(2, 2)

            compiled = torch.compile(apply, mode="reduce-overhead")
            saved = []
            for offset in range(6):
                x = torch.tensor([offset, offset + 1], device="cpu")
                out = compiled(x)
                self.assertEqual(out.device.type, "cuda")
                expected = [[offset + 2, offset + 3], [3 * offset, 3 * (offset + 1)]]
                self.assertEqual(out.tolist(), expected)
                saved.append((out, expected))
            self.assertGreater(compiled.stats["graph"], 0, compiled.graph_refused)
            for out, expected in saved:
                self.assertEqual(out.tolist(), expected)

    def test_aliased_outputs_preserve_same_call_storage_aliasing_across_graph_replay(self):
        with torch.no_grad(), jt.flag_scope(backend_fallback="error"):
            # Host-prefix concat returning (z, z.view(2, 2)) must replay via CUDA
            # graph, preserve live same-call aliasing in both directions, and keep
            # earlier calls isolated from later replays.
            def apply_host_view(x):
                z = torch.cat((x + 2, x * 3)).cuda()
                return z, z.view(2, 2)

            compiled = torch.compile(apply_host_view, mode="reduce-overhead")
            saved = []
            for offset in range(6):
                x = torch.tensor([4.0 + offset, 5.0 + offset], device="cpu")
                z, view = compiled(x)
                exp = [6.0 + offset, 7.0 + offset, 12.0 + 3.0 * offset, 15.0 + 3.0 * offset]
                self.assertEqual(z.tolist(), exp)
                self.assertEqual(view.tolist(), [exp[:2], exp[2:]])
                z.add_(10.0)
                exp2 = [v + 10.0 for v in exp]
                self.assertEqual(view.tolist(), [exp2[:2], exp2[2:]])
                view.add_(5.0)
                exp3 = [v + 5.0 for v in exp2]
                self.assertEqual(z.tolist(), exp3)
                saved.append((z, view, exp3))
            self.assertGreater(compiled.stats["graph"], 0, compiled.graph_refused)
            for z_old, view_old, exp3 in saved:
                self.assertEqual(z_old.tolist(), exp3)
                self.assertEqual(view_old.tolist(), [exp3[:2], exp3[2:]])

            # Reversed order (view first, contiguous owner second) and non-contiguous transpose.
            def apply_rev_and_t(x):
                z = (x * 2.0 + 1.0).view(2, 2)
                return z.t(), z

            compiled_t = torch.compile(apply_rev_and_t, mode="reduce-overhead")
            for offset in range(6):
                x = torch.tensor([1.0 + offset, 2.0, 3.0, 4.0], device="cuda")
                zt, z = compiled_t(x)
                z.add_(10.0)
                self.assertEqual(zt.tolist(), z.t().tolist())
            self.assertGreater(compiled_t.stats["graph"], 0, compiled_t.graph_refused)

            # Overlapping slices without a single covering returned output must
            # decline capture and preserve eager aliasing on every call.
            def apply_overlap(x):
                z = x * 2.0 + 1.0
                return z[:3], z[1:]

            compiled_ov = torch.compile(apply_overlap, mode="reduce-overhead")
            for offset in range(6):
                x = torch.tensor([1.0 + offset, 2.0, 3.0, 4.0], device="cuda")
                a, b = compiled_ov(x)
                a.add_(10.0)
                self.assertEqual(b[:2].tolist(), a[1:].tolist())
            self.assertIsNotNone(compiled_ov.refused)

    def test_step_guards_small_tensor_reads_used_by_python(self):
        with torch.no_grad(), jt.flag_scope(backend_fallback="error"):
            sizes = torch.tensor([3, 1], device=self.device)

            def apply(values):
                extent = sizes.max().item()
                prefix = torch.arange(extent, device=self.device).cumsum(0)
                indices = (prefix + sizes[1]).tolist()
                return values[indices] * 2

            compiled = torch.compile(apply, mode="reduce-overhead")
            for offset in range(6):
                values = torch.arange(10, device=self.device) + offset
                self.assertEqual(compiled(values).tolist(), [2 + 2 * offset, 4 + 2 * offset, 8 + 2 * offset])
            self.assertIsNone(compiled.refused)
            self.assertGreater(compiled.stats["graph"], 0)

            sizes.copy_(torch.tensor([4, 2], device=self.device))
            self.assertEqual(compiled(values).tolist(), [14, 16, 20, 26])
            self.assertEqual(compiled.stats["captured"], 2)

    def test_step_refuses_a_list_read_from_a_runtime_input(self):
        with torch.no_grad(), jt.flag_scope(backend_fallback="error"):
            def apply(sizes, values):
                return values[:sum(sizes.tolist())] + 1

            compiled = torch.compile(apply, mode="reduce-overhead")
            values = torch.arange(6, device=self.device)
            for size in (2, 3, 4):
                sizes = torch.tensor([size, 1], device=self.device)
                self.assertEqual(compiled(sizes, values).tolist(), list(range(1, size + 2)))
            self.assertIn("read a value back", compiled.refused)
            self.assertEqual(compiled.stats["replayed"], 0)

    def test_step_guards_a_read_from_compacted_constant_metadata(self):
        with torch.no_grad(), jt.flag_scope(backend_fallback="error"):
            indices = torch.arange(192, device=self.device)
            mask = (indices % 2) == 0
            values = torch.tensor([1], device=self.device)

            def apply(x):
                return x + sum(indices[mask].tolist())

            compiled = torch.compile(apply, mode="reduce-overhead")
            for _ in range(6):
                self.assertEqual(compiled(values).item(), 9121)
            self.assertIsNone(compiled.refused)
            self.assertGreater(compiled.stats["graph"], 0)
            mask.copy_(~mask)
            self.assertEqual(compiled(values).item(), 9217)
            self.assertEqual(compiled.stats["captured"], 2)

    def test_no_grad_boolean_row_assignment_replays(self):
        with torch.no_grad(), jt.flag_scope(backend_fallback="error"):
            update = torch.tensor([[7., 8.], [9., 10.]], device=self.device)

            def apply(values, mask):
                result = values + 1
                result[mask, :] = update
                return result

            compiled = torch.compile(apply, mode="reduce-overhead")
            for offset in range(6):
                values = torch.full((4, 2), float(offset), device=self.device)
                first_row = offset % 2 == 0
                selection = np.array([first_row, True, not first_row, False])
                mask = torch.tensor(selection, device=self.device)
                expected = np.full((4, 2), offset + 1.)
                expected[selection] = [[7., 8.], [9., 10.]]
                np.testing.assert_array_equal(compiled(values, mask).cpu().numpy(), expected)
            self.assertIsNone(compiled.refused)
            self.assertGreater(compiled.stats["graph"], 0)

    device = "cuda"

    def test_the_step_is_recorded_as_one_launch(self):
        feeds = self._feeds(10)
        expected = [self._eager(x, t) for x, t in feeds]
        with torch.no_grad():
            results = [self.compiled(x, t, context=self.context) for x, t in feeds]
        # Returns the pools' cached blocks to the driver: a recording that
        # still pointed at a workspace it had freed would now fault.
        jt.gc()
        with torch.no_grad():
            results += [self.compiled(x, t, context=self.context) for x, t in feeds]
        for got, (want_y, _) in zip(results, expected + expected):
            np.testing.assert_allclose(got["out"].sample.cpu().numpy(), want_y,
                                       rtol=1e-5, atol=1e-5)
        replay = self.compiled._replay
        self.assertIsNone(replay._graph_refused)
        self.assertGreater(replay.stats["graph"], len(feeds))


    def test_a_recording_owns_the_workspaces_it_used(self):
        # An fp16 cuDNN convolution takes a workspace from the temporary pool
        # and frees it when it returns -- in the middle of the recording. The
        # recorded kernel keeps the address, so the block must stay with the
        # recording: `jt.gc()` otherwise handed it back to the driver and the
        # next launch died with an illegal address.
        torch.manual_seed(0)
        model = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
                              nn.Conv2d(64, 64, 3, padding=1)).to("cuda", torch.float16).eval()
        compiled = torch.compile(model, mode="reduce-overhead")
        feeds = [torch.randn(2, 64, 64, 64, device="cuda", dtype=torch.float16)
                 for _ in range(8)]
        jt.flags.auto_graph_replay = 0
        try:
            with torch.no_grad():
                expected = [model(x).float().cpu().numpy() for x in feeds]
                for x, want in zip(feeds, expected):
                    got = compiled(x).float().cpu().numpy()
                    jt.gc()
                    np.testing.assert_allclose(got, want, rtol=1e-2, atol=1e-2)
        finally:
            jt.flags.auto_graph_replay = 1
        self.assertIsNone(compiled._replay._graph_refused)
        self.assertGreater(compiled._replay.stats["graph"], 0)


class TestCompileReplayCpu(_Case, unittest.TestCase):
    device = "cpu"


class _Training:
    """`torch.compile(train_step, mode="reduce-overhead")` replays the whole step.

    Every test runs the same step on an eager twin and asks for the same
    numbers: the losses, the parameters, and the books the optimizer keeps.
    """

    device = "cpu"

    def _run(self, compiled, optimizer="adamw", steps=10, between=None):
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 4)).to(self.device)
        if optimizer == "adamw":
            opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        elif optimizer == "sgd":
            opt = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.9)
        else:
            opt = torch.optim.RMSprop(model.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=3, gamma=0.5)
        rng = np.random.RandomState(0)
        data = [(torch.tensor(rng.randn(16, 8).astype("float32"), device=self.device),
                 torch.tensor(rng.randn(16, 4).astype("float32"), device=self.device))
                for _ in range(steps)]

        def step(x, y):
            opt.zero_grad(set_to_none=True)
            loss = ((model(x) - y) ** 2).mean()
            loss.backward()
            opt.step()
            return loss

        run = torch.compile(step, mode="reduce-overhead") if compiled else step
        losses = []
        for i, (x, y) in enumerate(data):
            losses.append(float(run(x, y)))
            sched.step()
            if between is not None:
                between(model)
        params = [p.detach().cpu().numpy() for p in model.parameters()]
        return losses, params, opt, run

    def _compare(self, **kwargs):
        want = self._run(False, **kwargs)
        got = self._run(True, **kwargs)
        np.testing.assert_allclose(got[0], want[0], rtol=1e-5, atol=1e-6)
        for g, w in zip(got[1], want[1]):
            np.testing.assert_allclose(g, w, rtol=1e-5, atol=1e-6)
        return got[2], want[2], got[3]

    def test_an_adamw_step_is_replayed_with_its_schedule(self):
        opt, eager_opt, run = self._compare()
        if self.device == "cuda":
            # Only the fused update reads its step and learning rate on the
            # device; the per-parameter one bakes them in and is refused, and
            # then runs as written -- which the comparison above covers.
            self.assertIsNone(run.refused)
            self.assertGreater(run.stats["replayed"], 0)
        else:
            self.assertIn("bakes its step count", run.refused)
        # The step counts the optimizer reports advance on every replay.
        self.assertEqual(opt.n_step, eager_opt.n_step)
        self.assertEqual(opt.param_groups[0]["param_steps"] if "param_steps" in opt.param_groups[0]
                         else None,
                         eager_opt.param_groups[0]["param_steps"]
                         if "param_steps" in eager_opt.param_groups[0] else None)

    def test_reading_parameters_between_steps_changes_nothing(self):
        # Reading a parameter migrates it to the host; a device recording that
        # kept its old address would update memory that is no longer it.
        self._compare(between=lambda model: [p.detach().cpu() for p in model.parameters()])

    def test_an_optimizer_it_cannot_replay_runs_as_written(self):
        opt, _, run = self._compare(optimizer="rmsprop")
        self.assertIsNotNone(run.refused)

    def test_an_sgd_step_is_replayed_with_its_schedule(self):
        # The fused SGD reads its rate on the device, and its momentum buffers
        # are written in place, so a replay continues them.
        opt, eager_opt, run = self._compare(optimizer="sgd")
        self.assertEqual(opt.n_step, eager_opt.n_step)
        if self.device == "cuda":
            self.assertIsNone(run.refused)
            self.assertGreater(run.stats["replayed"], 0)


class TestCompileTrainingCpu(_Training, unittest.TestCase):
    device = "cpu"

    def test_each_replayed_step_runs_on_the_batch_it_was_given(self):
        # The capture's last act is to commit the state writes, which first
        # resolves the backward's saved readers -- the forward. Run outside
        # `keep_graph`, that batch finishes the forward, and every replay then
        # reuses the captured batch's activations: the loss and the gradients
        # belong to the batch the capture saw. No schedule and no momentum are
        # involved here, so a divergence can only be the batch itself.
        def run(compiled):
            torch.manual_seed(0)
            model = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 4))
            opt = torch.optim.SGD(model.parameters(), lr=1e-2)
            rng = np.random.RandomState(0)
            data = [(torch.tensor(rng.randn(16, 8).astype("float32")),
                     torch.tensor(rng.randn(16, 4).astype("float32")))
                    for _ in range(4)]

            def step(x, y):
                opt.zero_grad(set_to_none=True)
                loss = ((model(x) - y) ** 2).mean()
                loss.backward()
                opt.step()
                return loss

            f = torch.compile(step, mode="reduce-overhead") if compiled else step
            losses = [float(f(x, y)) for x, y in data]
            return losses, [p.detach().cpu().numpy() for p in model.parameters()], f

        want_losses, want_params, _ = run(False)
        got_losses, got_params, f = run(True)
        np.testing.assert_allclose(got_losses, want_losses, rtol=1e-5, atol=1e-6)
        for g, w in zip(got_params, want_params):
            np.testing.assert_allclose(g, w, rtol=1e-5, atol=1e-6)
        # One eager call establishes the signature, the next is captured, and
        # both after that replay -- otherwise the comparison above proves
        # nothing about replay.
        self.assertEqual(f.stats["captured"], 1)
        self.assertEqual(f.stats["replayed"], 2)


@unittest.skipIf(not _test_capability.check_accelerator("cuda", backend=jt).enabled,
                 "no usable CUDA in this build")
class TestCompileTrainingCuda(_Training, unittest.TestCase):
    device = "cuda"

    def test_replay_resumes_the_restored_gradient_scaler(self):
        weight = nn.Parameter(torch.ones(256, device="cuda"))
        opt = torch.optim.AdamW([weight], lr=1e-3)
        scaler = torch.amp.GradScaler("cuda", init_scale=8., growth_interval=2)

        def step(x):
            opt.zero_grad(set_to_none=True)
            loss = (weight * x).square().mean()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            return loss

        run = torch.compile(step, mode="reduce-overhead")
        x = torch.ones(256, device="cuda")
        for _ in range(4):
            run(x)
        self.assertEqual(scaler.get_scale(), 32.)
        replays = run.stats["replayed"]
        self.assertGreater(replays, 0)

        # Same policy, different scale and one clean step towards growth.
        scaler.load_state_dict({**scaler.state_dict(), "scale": 128., "_growth_tracker": 1})
        for expected in (256., 256., 512., 512.):
            run(x)
            self.assertEqual(scaler.get_scale(), expected)
        self.assertGreater(run.stats["replayed"], replays)

    def test_a_gradient_scaler_skips_overflows_on_the_device(self):
        # The scaler decides on the device, not by reading its found-inf back:
        # the fused AdamW skips a flagged step in the kernel, and the scale
        # backs off and grows as arithmetic on device state the capture keeps.
        # One batch in four is scaled up until its gradients overflow.
        rng = np.random.default_rng(0)
        data = [(torch.tensor(rng.standard_normal((32, 64)).astype("float32")
                              * (1e10 if i == 2 else 1), device="cuda"),
                 torch.tensor(rng.standard_normal((32, 16)).astype("float32"), device="cuda"))
                for i in range(4)]
        init = [rng.standard_normal(shape).astype("float32") * 0.1
                for shape in ((256, 64), (256,), (16, 256), (16,))]

        def run(compiled):
            model = nn.Sequential(nn.Linear(64, 256), nn.GELU(), nn.Linear(256, 16)).cuda()
            with torch.no_grad():
                for p, value in zip(model.parameters(), init):
                    p.copy_(torch.tensor(value, device="cuda"))
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            scaler = torch.amp.GradScaler("cuda", init_scale=2.0 ** 100, growth_interval=3)

            def step(x, y):
                opt.zero_grad(set_to_none=True)
                loss = ((model(x) - y) ** 2).mean()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                return loss
            f = torch.compile(step, mode="reduce-overhead") if compiled else step
            scales = []
            for i in range(12):
                f(*data[i % 4])
                scales.append(scaler.get_scale())
            return scales, [p.detach().cpu().numpy() for p in model.parameters()], f
        want_scales, want_params, _ = run(False)
        got_scales, got_params, f = run(True)
        self.assertEqual(got_scales, want_scales)
        self.assertLess(min(want_scales), 2.0 ** 100)       # it did skip
        for g, w in zip(got_params, want_params):
            np.testing.assert_allclose(g, w, rtol=1e-5, atol=1e-6)
        self.assertIsNone(f.refused)
        self.assertEqual(f.stats["captured"], 1)

    def test_the_step_is_recorded_as_one_launch(self):
        _, _, run = self._compare(steps=12)
        self.assertIsNone(run._graph_refused)
        self.assertGreater(run.stats["graph"], 0)

    def test_batch_norm_statistics_are_written_back_in_the_graph(self):
        # The running statistics are rebound every step, out of place; the
        # replay writes all of them back with one `write_back` op in its
        # graph rather than one copy each.
        def run(compiled):
            torch.manual_seed(0)
            model = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(),
                                  nn.Conv2d(8, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(),
                                  nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 4)).cuda()
            opt = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.9)
            rng = np.random.RandomState(0)

            def step(x):
                opt.zero_grad(set_to_none=True)
                loss = model(x).square().mean()
                loss.backward()
                opt.step()
                return loss

            fn = torch.compile(step, mode="reduce-overhead") if compiled else step
            losses = []
            for _ in range(8):
                losses.append(float(fn(torch.tensor(rng.randn(4, 3, 8, 8).astype("float32")).cuda())))
                # A device-wide sync between steps must not run -- and so
                # finish -- the write-back the capture added to its graph.
                torch.cuda.synchronize()
            state = [t.detach().cpu().numpy() for t in model.state_dict().values()
                     if t.dtype == torch.float32]
            return losses, state, fn
        want = run(False)
        got = run(True)
        np.testing.assert_allclose(got[0], want[0], rtol=1e-4, atol=1e-6)
        for g, w in zip(got[1], want[1]):
            np.testing.assert_allclose(g, w, rtol=1e-4, atol=1e-5)
        fn = got[2]
        self.assertIsNone(fn._graph_refused)
        self.assertEqual(fn.stats["captured"], 1)
        self.assertGreater(fn.stats["graph"], 0)
        self.assertTrue(all(inplace for *_, inplace in fn._capture.state))

    def test_an_sgd_step_updates_its_parameters_in_place(self):
        # The fused SGD writes the parameters where they are, as the fused
        # AdamW does, so a replay has nothing to copy back into them: a
        # ResNet-50 step used to end in 320 copies.
        _, _, run = self._compare(optimizer="sgd")
        self.assertTrue(run._capture.state)
        self.assertTrue(all(inplace for *_, inplace in run._capture.state))





if __name__ == "__main__":
    unittest.main()
