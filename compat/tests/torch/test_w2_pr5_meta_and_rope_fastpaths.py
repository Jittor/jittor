import gc
import sys
import types
import unittest

import jittor as jt
import numpy as np
import torch
from jittor.compat.torch import optimizer_adam
from jittor.compat.torch.installers.cuda import api as cuda_api
from jittor.compat.torch.installers.tensor import method_api, subclass_support


def _np_ref_rope(q_np, cos_np, sin_np, dtype_np):
    half = q_np.shape[-1] // 2
    q_rot = np.concatenate([-q_np[..., half:], q_np[..., :half]], axis=-1)
    p1 = (q_np.astype(np.float32) * cos_np.astype(np.float32)).astype(dtype_np)
    p2 = (q_rot.astype(np.float32) * sin_np.astype(np.float32)).astype(dtype_np)
    return (p1.astype(np.float32) + p2.astype(np.float32)).astype(dtype_np)


class TestW2PR5MetaAndRoPEFastpaths(unittest.TestCase):
    def test_tensor_and_parameter_use_c_meta_base(self):
        base = jt.core._tensor_meta_base()
        self.assertIsInstance(base, type)
        self.assertTrue(issubclass(type(torch.Tensor), base))
        self.assertTrue(issubclass(type(torch.nn.Parameter), base))
        self.assertNotIn("__getattribute__", type(torch.Tensor).__dict__)
        self.assertNotIn("__getattribute__", type(torch.nn.Parameter).__dict__)

    def test_self_named_dunders_match_subclass_support_and_wrap_unbound(self):
        seen = []

        class Logged(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types_, args=(), kwargs=None):
                seen.append(getattr(func, "__name__", str(func)))
                return super().__torch_function__(func, types_, args, kwargs or {})

        t = Logged(torch.randn(4))
        expected_dunders = sorted(
            k for k, v in subclass_support._DUNDER_TF_MAP.items() if v[0] == k
        )
        self.assertEqual(
            expected_dunders,
            [
                "__bool__",
                "__complex__",
                "__contains__",
                "__float__",
                "__format__",
                "__getitem__",
                "__index__",
                "__int__",
                "__len__",
                "__matmul__",
                "__repr__",
                "__reversed__",
                "__setitem__",
            ],
        )

        fn1 = torch.Tensor.sin
        fn2 = torch.Tensor.sin
        self.assertIs(fn1, fn2)
        out = fn1(t)
        self.assertIs(type(out), Logged)
        self.assertIn("sin", seen)

        seen.clear()
        item_fn = torch.Tensor.__getitem__
        out_item = item_fn(t, slice(0, 2))
        self.assertIs(type(out_item), Logged)
        self.assertIn("__getitem__", seen)

        self.assertEqual(type(torch.Tensor.shape).__name__, "getset_descriptor")
        self.assertIsInstance(torch.Tensor.requires_grad, property)
        self.assertIs(torch.Tensor.__dict__["_torch_unbound_tf_enabled"], True)

    def test_unbound_dynamic_monkeypatch_invalidation(self):
        orig = torch.Tensor.__dict__.get("_w2_pr5_dummy_op", None)
        try:
            def f1(self):
                return self + 1

            def f2(self):
                return self + 2

            torch.Tensor._w2_pr5_dummy_op = f1
            self.assertIs(torch.Tensor._w2_pr5_dummy_op, f1)

            torch.Tensor.w2_pr5_pub_op = f1
            w1 = torch.Tensor.w2_pr5_pub_op
            self.assertFalse(hasattr(w1, "__wrapped__"))
            self.assertEqual(w1(torch.tensor(1.0)).item(), 2.0)
            self.assertIs(torch.Tensor.w2_pr5_pub_op, w1)

            torch.Tensor.w2_pr5_pub_op = f2
            w2 = torch.Tensor.w2_pr5_pub_op
            self.assertIsNot(w1, w2)
            self.assertFalse(hasattr(w2, "__wrapped__"))
            self.assertEqual(w2(torch.tensor(1.0)).item(), 3.0)
        finally:
            if hasattr(torch.Tensor, "w2_pr5_pub_op"):
                delattr(torch.Tensor, "w2_pr5_pub_op")
            if orig is None and hasattr(torch.Tensor, "_w2_pr5_dummy_op"):
                delattr(torch.Tensor, "_w2_pr5_dummy_op")

    def test_meta_p0_1_failed_helper_import_raises_python_error(self):
        # P0-1: Missing helper module inside tp_getattro must raise Python
        # exception rather than aborting via C++ throw.
        mod_name = "jittor.compat.torch.installers.tensor.subclass_support"
        orig_mod = sys.modules.get(mod_name)
        meta = jt.core._tensor_meta_base()

        class Dummy(metaclass=meta):
            _torch_unbound_tf_enabled = True

            def foo(self):
                return 1

        try:
            sys.modules[mod_name] = None  # Forces ModuleNotFoundError on PyImport_Import
            with self.assertRaises(ModuleNotFoundError):
                _ = Dummy.foo
        finally:
            if orig_mod is not None:
                sys.modules[mod_name] = orig_mod
            else:
                sys.modules.pop(mod_name, None)

    def test_meta_p0_2_and_p2_2_cache_reentrancy_and_dict_exemption(self):
        # P2-2: __dict__ lookup must bypass _torch_unbound_tf_enabled truthiness.
        meta = jt.core._tensor_meta_base()

        class RaisingBool:
            def __bool__(self):
                raise ValueError("bool evaluated on __dict__")

        class BadFlag(metaclass=meta):
            _torch_unbound_tf_enabled = RaisingBool()

            def bar(self):
                return 2

        d = vars(BadFlag)
        self.assertIn("_torch_unbound_tf_enabled", d)
        with self.assertRaises(ValueError):
            _ = BadFlag.bar

        # P0-2: str subclass raising in __hash__ must propagate ValueError,
        # and mutating/deleting the class cache during lookup must stay safe.
        class BadStr(str):
            def __new__(cls, val, fail_after):
                obj = super().__new__(cls, val)
                obj._n = 0
                obj._fail_after = fail_after
                return obj

            def __hash__(self):
                self._n += 1
                if self._n > self._fail_after:
                    raise ValueError("bad hash in cache lookup")
                return super().__hash__()

        # Prime sin in cache, then probe with a str subclass that raises on the
        # unbound cache lookup after PyType_Type.tp_getattro resolves the method.
        _ = torch.Tensor.sin
        raised = False
        for k in range(1, 12):
            try:
                getattr(torch.Tensor, BadStr("sin", k))
            except ValueError:
                raised = True
                break
            except AttributeError:
                continue
        self.assertTrue(raised, "Expected ValueError from str subclass __hash__ during cache lookup")

        class MutatingKey(str):
            def __hash__(self):
                return hash("mut_fn")

            def __eq__(self, other):
                if other == "mut_fn":
                    type.__setattr__(ReEntrant, "_torch_unbound_dispatch_cache", {})
                return super().__eq__(other)

        class ReEntrant(metaclass=meta):
            _torch_unbound_tf_enabled = True

            def mut_fn(self):
                return 3

        _ = ReEntrant.mut_fn
        cache = ReEntrant.__dict__["_torch_unbound_dispatch_cache"]
        cache[MutatingKey("mut_fn")] = cache.pop("mut_fn")
        res = getattr(ReEntrant, "mut_fn")
        self.assertTrue(callable(res))

    def test_meta_p1_5_cooperative_multiple_inheritance_and_custom_getattribute(self):
        # P1-5: Cooperative multiple inheritance with a sibling metaclass
        # following _TensorMetaBase in MRO must invoke OtherMeta.__getattribute__.
        other_hits = []

        class OtherMeta(type):
            def __getattribute__(cls, name):
                if name == "coop_probe":
                    other_hits.append(name)
                    return "other"
                return super().__getattribute__(name)

        class MixedMeta(type(torch.Tensor), OtherMeta):
            pass

        class MixedTensor(torch.Tensor, metaclass=MixedMeta):
            coop_probe = "own"

        self.assertEqual(MixedTensor.coop_probe, "other")
        self.assertEqual(other_hits, ["coop_probe"])

        # Direct metaclass __getattribute__ override is honored during F.linear.
        hits = []

        class CustomMeta(type(torch.nn.Parameter)):
            def __getattribute__(cls, name):
                hits.append(name)
                return super().__getattribute__(name)

        class CustomParam(torch.nn.Parameter, metaclass=CustomMeta):
            pass

        w = CustomParam(torch.randn(8, 8))
        x = torch.randn(4, 8)
        hits.clear()
        y = torch.nn.functional.linear(x, w)
        jt.sync_all(True)
        self.assertEqual(tuple(y.shape), (4, 8))
        self.assertTrue(len(hits) > 0, "CustomMeta.__getattribute__ was bypassed during F.linear")
        del w, x, y
        gc.collect()

    def test_p1_4_adam_pack_updates_canonical_fastpath(self):
        # Positive assertion (P2-3): canonical types hit native packing fast path
        # across CPU, CUDA, and ACL backends.
        p = torch.nn.Parameter(torch.randn(4, requires_grad=True))
        m, v, g = [torch.zeros(4) for _ in range(3)]
        frontend = optimizer_adam.get_install_context(jt).target_namespace
        canonical_types = (jt.Var, frontend.Tensor, frontend.nn.Parameter)

        packed = jt.core._try_pack_optimizer_updates(
            [(p, m, v, g, 0)],
            [(torch.ones(4), torch.ones(4), torch.ones(4))],
            canonical_types,
            method_api._optimizer_update,
            optimizer_adam._BATCH_UPDATE_PROTOCOL,
        )
        self.assertIsNotNone(packed)

    def test_p1_4_adam_entries_protocol_rejects_metaclass_descriptor_shadowing_cuda(self):
        # Dedicated CUDA test (explicitly skipped on non-CUDA backends so
        # coverage is visible) verifying positive control on a ShadowParam
        # instance BEFORE installing each metaclass descriptor, followed by
        # immediate decline once _frontend_native_requires_grad, shape, or
        # requires_grad is shadowed on the metaclass.
        is_cuda_backend = (
            torch.cuda.is_available()
            and not getattr(jt.compiler, "has_acl", False)
            and not getattr(jt.compiler, "has_rocm", False)
        )
        if not is_cuda_backend:
            self.skipTest("native _try_optimizer_adam_entries requires CUDA backend")

        frontend = optimizer_adam.get_install_context(jt).target_namespace
        base_param = frontend.nn.Parameter

        # Canonical positive assertion
        p_cu = base_param(torch.randn(4, device="cuda", requires_grad=True))
        opt = torch.optim.AdamW([p_cu], lr=1e-2, fused=True)
        p_cu.grad = torch.ones(4, device="cuda")
        opt.step()
        p_cu.grad = torch.ones(4, device="cuda")
        pg = opt.param_groups[0]
        collected = jt.core._try_optimizer_adam_entries(
            pg, pg["grads"], pg["_torch_steps"],
            (jt.core.Var, frontend.Tensor, base_param),
            optimizer_adam._ADAM_METADATA_PROTOCOL,
            False,
        )
        self.assertIsNotNone(collected)
        self.assertEqual(len(collected), 1)
        self.assertIs(collected[0][0], p_cu)

        # Positive control + negative assertions using an actual ShadowParam
        # instance so exact-type validation passes and only metaclass descriptor
        # shadowing changes between the control and guarded checks.
        for attr_name in ("_frontend_native_requires_grad", "shape", "requires_grad"):
            ShadowMeta = type(f"ShadowMeta_{attr_name}", (type(base_param),), {})
            ShadowParam = ShadowMeta(f"ShadowParam_{attr_name}", (base_param,), {})
            sp = ShadowParam(torch.randn(4, device="cuda", requires_grad=True))
            opt_sp = torch.optim.AdamW([sp], lr=1e-2, fused=True)
            sp.grad = torch.ones(4, device="cuda")
            opt_sp.step()
            sp.grad = torch.ones(4, device="cuda")
            pg_sp = opt_sp.param_groups[0]
            types_sp = (jt.core.Var, frontend.Tensor, ShadowParam)

            # Positive control BEFORE installing metaclass descriptor: MUST hit!
            control = jt.core._try_optimizer_adam_entries(
                pg_sp, pg_sp["grads"], pg_sp["_torch_steps"],
                types_sp, optimizer_adam._ADAM_METADATA_PROTOCOL, False,
            )
            self.assertIsNotNone(
                control,
                f"Positive control for ShadowParam_{attr_name} unexpectedly declined",
            )
            self.assertEqual(len(control), 1)
            self.assertIs(control[0][0], sp)

            # Now install metaclass descriptor shadowing attr_name: MUST decline!
            setattr(ShadowMeta, attr_name, property(lambda cls: None))
            declined = jt.core._try_optimizer_adam_entries(
                pg_sp, pg_sp["grads"], pg_sp["_torch_steps"],
                types_sp, optimizer_adam._ADAM_METADATA_PROTOCOL, False,
            )
            self.assertIsNone(
                declined,
                f"Metaclass shadowing {attr_name} was not declined",
            )

    def test_p1_3_py39_same_globals_builtins_guard(self):
        # P1-3: Replacing globals["__builtins__"] on a same-globals frame or
        # passing custom builtins must never fool optimizer_function_bindings.
        p = torch.nn.Parameter(torch.randn(2))
        m, v, g = [torch.zeros(2) for _ in range(3)]
        vals = tuple(torch.ones(2) for _ in range(3))
        frontend = optimizer_adam.get_install_context(jt).target_namespace
        types_ = (jt.Var, frontend.Tensor, frontend.nn.Parameter)

        def _make_proto_in_env(builtins_val):
            ns = {
                "__builtins__": builtins_val,
                "_optimizer_update": method_api._optimizer_update,
            }
            exec(
                "def fn():\n    return (type, list, tuple, len, zip, getattr, any)\n"
                "def call_pack(a, u, t, w, pr):\n"
                "    import jittor as _jt\n"
                "    return _jt.core._try_pack_optimizer_updates(a, u, t, w, pr)\n",
                ns,
            )
            fn = ns["fn"]
            proto = (fn, fn.__code__, optimizer_adam._BATCH_UPDATE_PROTOCOL[2])
            return ns, proto

        # Exact module builtins should be accepted (Python 3.9+ parity).
        import builtins as _builtins_mod
        ns_mod, proto_mod = _make_proto_in_env(_builtins_mod)
        self.assertIsNotNone(
            jt.core._try_pack_optimizer_updates(
                [(p, m, v, g, 0)], [vals], types_, method_api._optimizer_update, proto_mod
            )
        )

        # Same-globals frame with overridden getattr in f_builtins, even if
        # ns["__builtins__"] is restored to normal builtins inside the frame,
        # must still be declined on Python 3.9 (and Python 3.10+).
        custom_b = dict(vars(_builtins_mod))
        custom_b["getattr"] = lambda o, n, *a: getattr(o, n, *a)
        ns_bad, proto_bad = _make_proto_in_env(custom_b)
        exec(
            "def run_replaced(a, u, t, w, pr, clean_b):\n"
            "    import jittor as _jt\n"
            "    globals()['__builtins__'] = clean_b\n"
            "    return _jt.core._try_pack_optimizer_updates(a, u, t, w, pr)\n",
            ns_bad,
        )
        res = ns_bad["run_replaced"](
            [(p, m, v, g, 0)], [vals], types_, method_api._optimizer_update, proto_bad, _builtins_mod
        )
        self.assertIsNone(res)

    def test_p2_1_torch_function_override_tracks_helper_replacement(self):
        orig = subclass_support._tensor_torch_function
        try:
            self.assertIsNone(cuda_api._torch_function_override(torch.Tensor))

            def replacement(cls, func, types_, args=(), kwargs=None):
                return orig(cls, func, types_, args, kwargs)

            subclass_support._tensor_torch_function = replacement
            # Existing Tensor.__torch_function__ now differs from replaced helper.
            self.assertIsNotNone(cuda_api._torch_function_override(torch.Tensor))
        finally:
            subclass_support._tensor_torch_function = orig
        self.assertIsNone(cuda_api._torch_function_override(torch.Tensor))

    def test_cuda_neox_rope_fusion_and_mutation_guards(self):
        if not torch.cuda.is_available():
            self.skipTest("accelerator required")
        is_acl = bool(getattr(jt.compiler, "has_acl", False))
        is_rocm = bool(getattr(jt.compiler, "has_rocm", False))
        is_cuda_native = bool(getattr(jt.flags, "use_cuda", 0)) and not is_acl and not is_rocm

        for dtype, np_dt in (
            (torch.bfloat16, np.float32),
            (torch.float16, np.float16),
            (torch.float32, np.float32),
        ):
            if dtype is torch.bfloat16 and not torch.cuda.is_bf16_supported():
                continue
            for head_dim in (64, 128):
                half = head_dim // 2
                q = torch.randn(2, 4, 64, head_dim, device="cuda", dtype=dtype)
                cos4 = torch.randn(1, 1, 64, head_dim, device="cuda", dtype=dtype)
                sin4 = torch.randn(1, 1, 64, head_dim, device="cuda", dtype=dtype)
                cos2 = cos4.squeeze(0).squeeze(0).contiguous()
                sin2 = sin4.squeeze(0).squeeze(0).contiguous()
                cos_big = torch.randn(1, 1, 96, head_dim, device="cuda", dtype=dtype)
                sin_big = torch.randn(1, 1, 96, head_dim, device="cuda", dtype=dtype)
                cos_sl = cos_big[:, :, 16:80, :]
                sin_sl = sin_big[:, :, 16:80, :]
                jt.sync_all(True)

                q_np = q.float().cpu().numpy()
                for label, cos, sin in (
                    ("4d_bcast", cos4, sin4),
                    ("2d_bcast", cos2, sin2),
                    ("sliced_offset", cos_sl, sin_sl),
                ):
                    c_np = cos.float().cpu().numpy()
                    s_np = sin.float().cpu().numpy()
                    ref_np = _np_ref_rope(q_np, c_np, s_np, np_dt)
                    with torch.no_grad():
                        q_rot = torch.cat((-q[..., half:], q[..., :half]), dim=-1)
                        out = q * cos + q_rot * sin
                        prod = out._producer_name()
                        # Reversed operand order: (q_rot * sin) + (q * cos)
                        q_rot_rev = torch.cat((-q[..., half:], q[..., :half]), dim=-1)
                        out_rev = (sin * q_rot_rev) + (cos * q)
                        prod_rev = out_rev._producer_name()
                    jt.sync_all(True)
                    if is_cuda_native:
                        self.assertEqual(prod, "code", f"expected fused code for {dtype} d={head_dim} {label}")
                        self.assertEqual(prod_rev, "code", f"expected fused code (rev) for {dtype} d={head_dim} {label}")
                    tol = 1e-4 if dtype is torch.float32 else (1e-1 if dtype is torch.bfloat16 else 2e-2)
                    self.assertLessEqual(float(np.abs(out.float().cpu().numpy() - ref_np).max()), tol)
                    self.assertLessEqual(float(np.abs(out_rev.float().cpu().numpy() - ref_np).max()), tol)

        # P1-1: Mutating sine product in-place before addition must NOT fuse into RoPE.
        q = torch.randn(2, 4, 32, 128, device="cuda", dtype=torch.bfloat16)
        cos = torch.randn(1, 1, 32, 128, device="cuda", dtype=torch.bfloat16)
        sin = torch.randn(1, 1, 32, 128, device="cuda", dtype=torch.bfloat16)
        jt.sync_all(True)
        with torch.no_grad():
            expected_cos_only = (q * cos).clone()
            jt.sync_all(True)
            q_rot = torch.cat((-q[..., 64:], q[..., :64]), dim=-1)
            term = q_rot * sin
            term.zero_()
            out_fwd = q * cos + term
            out_rev = term + q * cos
        jt.sync_all(True)
        self.assertLessEqual((out_fwd.float() - expected_cos_only.float()).abs().max().item(), 1e-2)
        self.assertLessEqual((out_rev.float() - expected_cos_only.float()).abs().max().item(), 1e-2)

        # P1-2: Mutating q_rot in-place before multiplication must NOT fuse into RoPE.
        with torch.no_grad():
            q_rot2 = torch.cat((-q[..., 64:], q[..., :64]), dim=-1)
            q_rot2.zero_()
            out_mut_rot = q * cos + q_rot2 * sin
        jt.sync_all(True)
        self.assertLessEqual((out_mut_rot.float() - expected_cos_only.float()).abs().max().item(), 1e-2)

        # P1-2: Unstamped / fake _jt_rotate_half_src on an arbitrary tensor must NOT fuse.
        with torch.no_grad():
            fake_rot = q.clone()
            fake_rot._jt_rotate_half_src = q
            out_fake = q * cos + fake_rot * sin
            expected_fake = (q * cos + q * sin).clone()
        jt.sync_all(True)
        self.assertLessEqual((out_fake.float() - expected_fake.float()).abs().max().item(), 1e-1)

        # Asymmetric case: stride-0 expanded cos vs dense non-broadcast sin of full shape.
        q_a = torch.randn(2, 4, 32, 64, device="cuda", dtype=torch.bfloat16)
        cos_exp = torch.randn(1, 1, 32, 64, device="cuda", dtype=torch.bfloat16).expand(2, 4, 32, 64)
        sin_dense = torch.randn(2, 4, 32, 64, device="cuda", dtype=torch.bfloat16)
        jt.sync_all(True)
        ref_a = _np_ref_rope(
            q_a.float().cpu().numpy(),
            cos_exp.float().cpu().numpy(),
            sin_dense.float().cpu().numpy(),
            np.float32,
        )
        with torch.no_grad():
            q_rot_a = torch.cat((-q_a[..., 32:], q_a[..., :32]), dim=-1)
            out_a = q_a * cos_exp + q_rot_a * sin_dense
        jt.sync_all(True)
        self.assertLessEqual(float(np.abs(out_a.float().cpu().numpy() - ref_a).max()), 1e-1)



    def test_str_subclass_ne_exception_propagates(self):
        class BadNeStr(str):
            def __ne__(self, other):
                raise ValueError("ne_boom")

        with self.assertRaisesRegex(ValueError, "ne_boom"):
            getattr(torch.Tensor, BadNeStr("add"))

        # Also verify when _torch_unbound_tf_enabled is False (Python evaluated
        # `name != "__dict__"` before checking the enabled flag).
        class SubDisabled(torch.Tensor):
            _torch_unbound_tf_enabled = False

        with self.assertRaisesRegex(ValueError, "ne_boom"):
            getattr(SubDisabled, BadNeStr("add"))

    def test_rope_rejects_stride0_mismatched_head_count(self):
        # A stride-0 expanded factor with shape [4, 5, 16, 128] is NOT
        # broadcast-compatible with q [4, 16, 16, 128] and must be declined
        # by _neox_rope (not collapsed to [1, 1, 16, 128] and accepted).
        q = torch.randn(4, 16, 16, 128, dtype=torch.float32)
        base = torch.randn(1, 1, 16, 128, dtype=torch.float32)
        jt.sync_all(True)
        cos_ok = base.expand(4, 16, 16, 128)
        cos_bad = base.expand(4, 5, 16, 128)
        sin_ok = base.expand(1, 1, 16, 128)
        # Positive: broadcast-compatible stride-0 expansion [4, 16, 16, 128] is accepted.
        self.assertTrue(jt.core._neox_rope(q, cos_ok, sin_ok, None))
        # Negative: mismatched head count [4, 5, 16, 128] MUST be rejected.
        self.assertIsNone(jt.core._neox_rope(q, cos_bad, sin_ok, None))
        self.assertIsNone(jt.core._neox_rope(q, sin_ok, cos_bad, None))
        # Negative (P0): expanded stride-0 last axis [1, 1, 16, 1] -> [4, 16, 16, 128]
        # MUST be rejected before admission (never collapsed to width 1).
        last_unit = torch.randn(1, 1, 16, 1, dtype=torch.float32)
        jt.sync_all(True)
        cos_last_bcast = last_unit.expand(4, 16, 16, 128)
        self.assertIsNone(jt.core._neox_rope(q, cos_last_bcast, sin_ok, None))
        self.assertIsNone(jt.core._neox_rope(q, cos_last_bcast, cos_last_bcast, None))


if __name__ == "__main__":
    unittest.main()
