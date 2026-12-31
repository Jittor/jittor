"""CI fast-path hit-rate and unified TensorTypeDispatchInfo cache guard tests.

Verifies that:
1. Canonical `jt.Var`, `torch.Tensor`, `torch.nn.Parameter`, and `torch.nn.Buffer`
   receive exact capability flags and hook classifications from the single C++
   `tensor_type_dispatch_info()` classifier.
2. All cache invalidation edge cases (attribute mutation & restoration, base-class
   mutation, in-place staticmethod/classmethod `__init__` reinitialization,
   metaclass mutation & cooperative multiple inheritance, heap-type GC collection,
   live disabled-sentinel and `_tensor_torch_function` swaps, policy epoch bump)
   behave identically across CPython 3.9-3.13.
3. Canonical `Tensor` / `Parameter` inputs hit native C++ fast paths (failing loud
   via deterministic fallback traps instead of silently falling back to Python) for
   `F.linear`, `torch.matmul`, `torch.bmm`, `AdamW` update packing / metadata
   collection, and `nn.Module` parameter collection.
"""

import gc
import unittest
import weakref

import numpy as np
import jittor as jt
import torch
import torch.nn as nn
import torch.nn.functional as F

from jittor.compat.torch import amp as torch_amp, native_api, optimizer_adam
from jittor.compat.torch.installers.cuda import api as cuda_api
from jittor.compat.torch.installers.tensor import method_api, subclass_support


# Mirror of TensorTypeFlag / TorchHookKind from src/bindings/pyjt/py_tensor_frontend.h
TTF_IS_VARHOLDER = 1 << 0
TTF_EXACT_VAR = 1 << 1
TTF_EXACT_TENSOR = 1 << 2
TTF_EXACT_PARAM = 1 << 3
TTF_EXACT_BUFFER = 1 << 4
TTF_IS_PARAM_SUBTYPE = 1 << 5
TTF_HAS_FRONTEND_MARKER = 1 << 6
TTF_STD_GETATTRO = 1 << 7
TTF_STD_SETATTRO = 1 << 8
TTF_STD_META = 1 << 9
TTF_NO_META_HOOKS = 1 << 10
TTF_NO_TYPE_WRAPPER_META = 1 << 11
TTF_NO_TYPE_JT_DISPATCH = 1 << 12
TTF_TF_WRAPPED = 1 << 13
TTF_TD_WRAPPED = 1 << 14
TTF_TF_USES_SENTINEL = 1 << 15

HOOK_ABSENT = 0
HOOK_DISABLED = 1
HOOK_CANONICAL_TENSOR_DEFAULT = 2
HOOK_ACTIVE_STATIC = 3
HOOK_DYNAMIC = 4

PLAIN_TYPE_REQ = (
    TTF_STD_GETATTRO
    | TTF_STD_META
    | TTF_NO_META_HOOKS
    | TTF_NO_TYPE_WRAPPER_META
    | TTF_NO_TYPE_JT_DISPATCH
)


def _is_cuda_backend():
    return (
        torch.cuda.is_available()
        and not getattr(jt.compiler, "has_acl", False)
        and not getattr(jt.compiler, "has_rocm", False)
    )


def _is_acl_backend():
    return bool(getattr(jt.compiler, "has_acl", False)) and bool(jt.flags.use_cuda)


def _is_cuda_or_acl():
    return _is_cuda_backend() or _is_acl_backend()


class TestUnifiedDispatchCapabilityCache(unittest.TestCase):
    def test_canonical_types_flags_and_hook_kinds(self):
        self.assertIsNone(jt.core._tensor_type_dispatch_flags(123))

        var_flags, var_tf, var_td = jt.core._tensor_type_dispatch_flags(jt.core.Var)
        self.assertEqual(var_flags & TTF_EXACT_VAR, TTF_EXACT_VAR)
        self.assertEqual(var_flags & TTF_IS_VARHOLDER, TTF_IS_VARHOLDER)
        self.assertEqual(var_flags & TTF_STD_META, TTF_STD_META)
        self.assertEqual(var_flags & TTF_NO_META_HOOKS, TTF_NO_META_HOOKS)
        self.assertEqual(var_tf, HOOK_ABSENT)
        self.assertEqual(var_td, HOOK_ABSENT)

        t_flags, t_tf, t_td = jt.core._tensor_type_dispatch_flags(torch.Tensor)
        self.assertEqual(t_flags & TTF_EXACT_TENSOR, TTF_EXACT_TENSOR)
        self.assertEqual(t_flags & PLAIN_TYPE_REQ, PLAIN_TYPE_REQ)
        self.assertEqual(t_tf, HOOK_CANONICAL_TENSOR_DEFAULT)
        self.assertEqual(t_td, HOOK_ABSENT)

        p_flags, p_tf, p_td = jt.core._tensor_type_dispatch_flags(nn.Parameter)
        self.assertEqual(p_flags & TTF_EXACT_PARAM, TTF_EXACT_PARAM)
        self.assertEqual(p_flags & TTF_IS_PARAM_SUBTYPE, TTF_IS_PARAM_SUBTYPE)
        self.assertEqual(p_flags & PLAIN_TYPE_REQ, PLAIN_TYPE_REQ)
        self.assertEqual(p_tf, HOOK_DISABLED)
        self.assertEqual(p_td, HOOK_ABSENT)

        buf_cls = getattr(nn, "Buffer", None)
        if buf_cls is not None:
            b_flags, b_tf, b_td = jt.core._tensor_type_dispatch_flags(buf_cls)
            self.assertEqual(b_flags & TTF_EXACT_BUFFER, TTF_EXACT_BUFFER)
            self.assertEqual(b_flags & PLAIN_TYPE_REQ, PLAIN_TYPE_REQ)
            self.assertIn(b_tf, (HOOK_ABSENT, HOOK_DISABLED))
            self.assertEqual(b_td, HOOK_ABSENT)

        # Repeated warm-cache reads remain exact and stable.
        for _ in range(8):
            self.assertEqual(jt.core._tensor_type_dispatch_flags(torch.Tensor), (t_flags, t_tf, t_td))
            self.assertEqual(jt.core._tensor_type_dispatch_flags(nn.Parameter), (p_flags, p_tf, p_td))

    def test_mutation_and_restoration_invalidate_cache(self):
        class SubParam(nn.Parameter):
            pass

        # Warm hit as Disabled
        f0, tf0, td0 = jt.core._tensor_type_dispatch_flags(SubParam)
        self.assertEqual(f0 & TTF_IS_PARAM_SUBTYPE, TTF_IS_PARAM_SUBTYPE)
        self.assertEqual(f0 & TTF_EXACT_PARAM, 0)
        self.assertEqual(tf0, HOOK_DISABLED)
        self.assertEqual(td0, HOOK_ABSENT)
        self.assertEqual(jt.core._tensor_type_dispatch_flags(SubParam), (f0, tf0, td0))

        # 1) Mutate __torch_function__ -> ActiveStatic, then restore -> Disabled
        SubParam.__torch_function__ = classmethod(lambda cls, func, types, args=(), kwargs=None: func(*args, **(kwargs or {})))
        f1, tf1, _ = jt.core._tensor_type_dispatch_flags(SubParam)
        self.assertEqual(tf1, HOOK_ACTIVE_STATIC)
        self.assertTrue(bool(f1 & TTF_TF_WRAPPED))
        del SubParam.__torch_function__
        self.assertEqual(jt.core._tensor_type_dispatch_flags(SubParam)[1], HOOK_DISABLED)

        # 2) Mutate __torch_dispatch__ -> ActiveStatic, then None -> Disabled, then delete -> Absent
        SubParam.__torch_dispatch__ = classmethod(lambda cls, func, types, args=(), kwargs=None: None)
        _, _, td2 = jt.core._tensor_type_dispatch_flags(SubParam)
        self.assertEqual(td2, HOOK_ACTIVE_STATIC)
        SubParam.__torch_dispatch__ = None
        _, _, td3 = jt.core._tensor_type_dispatch_flags(SubParam)
        self.assertEqual(td3, HOOK_DISABLED)
        del SubParam.__torch_dispatch__
        self.assertEqual(jt.core._tensor_type_dispatch_flags(SubParam)[2], HOOK_ABSENT)

        # 3) Mutate _torch_wrapper_meta & _jt_op_dispatch -> clear bits, then restore
        SubParam._torch_wrapper_meta = object()
        self.assertEqual(jt.core._tensor_type_dispatch_flags(SubParam)[0] & TTF_NO_TYPE_WRAPPER_META, 0)
        del SubParam._torch_wrapper_meta
        self.assertEqual(jt.core._tensor_type_dispatch_flags(SubParam)[0] & TTF_NO_TYPE_WRAPPER_META, TTF_NO_TYPE_WRAPPER_META)

        SubParam._jt_op_dispatch = object()
        self.assertEqual(jt.core._tensor_type_dispatch_flags(SubParam)[0] & TTF_NO_TYPE_JT_DISPATCH, 0)
        del SubParam._jt_op_dispatch
        self.assertEqual(jt.core._tensor_type_dispatch_flags(SubParam)[0] & TTF_NO_TYPE_JT_DISPATCH, TTF_NO_TYPE_JT_DISPATCH)

    def test_base_class_mutation_invalidates_derived_cache(self):
        class BaseP(nn.Parameter):
            pass

        class ChildP(BaseP):
            pass

        self.assertEqual(jt.core._tensor_type_dispatch_flags(ChildP)[1], HOOK_DISABLED)
        BaseP.__torch_function__ = staticmethod(lambda func, types, args=(), kwargs=None: func(*args, **(kwargs or {})))
        self.assertEqual(jt.core._tensor_type_dispatch_flags(ChildP)[1], HOOK_ACTIVE_STATIC)
        del BaseP.__torch_function__
        self.assertEqual(jt.core._tensor_type_dispatch_flags(ChildP)[1], HOOK_DISABLED)

    def test_inplace_staticmethod_and_classmethod_reinit_invalidates(self):
        # Mutating staticmethod/classmethod in-place via __init__ does NOT bump
        # tp_version_tag in CPython; live wrapper revalidation must catch it.
        sm = staticmethod(cuda_api._api_c_mod__disabled_torch_function_impl)
        td_sm = staticmethod(None)

        class ReinitParam(nn.Parameter):
            __torch_function__ = sm
            __torch_dispatch__ = td_sm

        f0, tf0, td0 = jt.core._tensor_type_dispatch_flags(ReinitParam)
        self.assertEqual(tf0, HOOK_DISABLED)
        self.assertEqual(td0, HOOK_DISABLED)
        self.assertTrue(bool(f0 & TTF_TF_WRAPPED))
        self.assertTrue(bool(f0 & TTF_TD_WRAPPED))

        # Reinitialize staticmethod in place -> becomes ActiveStatic immediately
        sm.__init__(lambda func, types, args=(), kwargs=None: func(*args, **(kwargs or {})))
        _, tf1, td1 = jt.core._tensor_type_dispatch_flags(ReinitParam)
        self.assertEqual(tf1, HOOK_ACTIVE_STATIC)
        self.assertEqual(td1, HOOK_DISABLED)

        # Reinitialize td staticmethod in place -> becomes ActiveStatic immediately
        td_sm.__init__(lambda func, types, args=(), kwargs=None: None)
        _, _, td2 = jt.core._tensor_type_dispatch_flags(ReinitParam)
        self.assertEqual(td2, HOOK_ACTIVE_STATIC)

        # Reinitialize to non-function callable -> becomes Dynamic
        class CallableObj:
            def __call__(self, *a, **kw):
                return None

        sm.__init__(CallableObj())
        _, tf3, _ = jt.core._tensor_type_dispatch_flags(ReinitParam)
        self.assertEqual(tf3, HOOK_DYNAMIC)

        # Restore back to canonical disabled sentinel -> Disabled again
        sm.__init__(cuda_api._api_c_mod__disabled_torch_function_impl)
        td_sm.__init__(None)
        _, tf4, td4 = jt.core._tensor_type_dispatch_flags(ReinitParam)
        self.assertEqual(tf4, HOOK_DISABLED)
        self.assertEqual(td4, HOOK_DISABLED)

    def test_metaclass_hooks_and_cooperative_mi_rejected(self):
        base_meta = type(nn.Parameter)

        class MutMeta(base_meta):
            pass

        class MetaParam(nn.Parameter, metaclass=MutMeta):
            pass

        # Ordinary subclass metaclass starts valid
        f0, tf0, td0 = jt.core._tensor_type_dispatch_flags(MetaParam)
        self.assertEqual(f0 & (TTF_STD_META | TTF_NO_META_HOOKS), TTF_STD_META | TTF_NO_META_HOOKS)
        self.assertEqual(tf0, HOOK_DISABLED)
        self.assertEqual(td0, HOOK_ABSENT)

        # Adding __getattr__ on metaclass immediately invalidates cached class
        MutMeta.__getattr__ = lambda cls, name: None
        f1, tf1, td1 = jt.core._tensor_type_dispatch_flags(MetaParam)
        self.assertEqual(f1 & TTF_NO_META_HOOKS, 0)
        self.assertEqual(tf1, HOOK_DYNAMIC)
        self.assertEqual(td1, HOOK_DYNAMIC)
        del MutMeta.__getattr__
        self.assertEqual(jt.core._tensor_type_dispatch_flags(MetaParam)[1], HOOK_DISABLED)

        # Cooperative multiple-inheritance metaclass is never treated as standard
        class MixinMeta(type):
            def __getattribute__(cls, name):
                return super().__getattribute__(name)

        class CoopMeta(base_meta, MixinMeta):
            pass

        class CoopParam(nn.Parameter, metaclass=CoopMeta):
            pass

        fc, tfc, tdc = jt.core._tensor_type_dispatch_flags(CoopParam)
        self.assertEqual(fc & TTF_STD_META, 0)
        self.assertEqual(tfc, HOOK_DYNAMIC)
        self.assertEqual(tdc, HOOK_DYNAMIC)

    def test_nonfunction_and_uninitialized_wrapper_reinit_revalidates(self):
        class CallableObj:
            def __call__(self, *args, **kwargs):
                return None

        # 1) staticmethod wrapping a non-function callable starts Dynamic,
        #    and MUST keep TTF_TF_WRAPPED so in-place __init__ revalidates.
        sm_callable = staticmethod(CallableObj())

        class WrappedCallableTF(nn.Parameter):
            __torch_function__ = sm_callable

        flags, tf_kind, _ = jt.core._tensor_type_dispatch_flags(WrappedCallableTF)
        self.assertEqual(tf_kind, HOOK_DYNAMIC)
        self.assertEqual(flags & TTF_TF_WRAPPED, TTF_TF_WRAPPED)

        sm_callable.__init__(cuda_api._api_c_mod__disabled_torch_function_impl)
        flags2, tf_kind2, _ = jt.core._tensor_type_dispatch_flags(WrappedCallableTF)
        self.assertEqual(tf_kind2, HOOK_DISABLED)
        self.assertEqual(flags2 & TTF_TF_WRAPPED, TTF_TF_WRAPPED)

        # 2) uninitialized staticmethod.__new__(staticmethod) starts Dynamic
        #    and MUST also revalidate once initialized in place.
        sm_uninit = staticmethod.__new__(staticmethod)

        class WrappedUninitTD(nn.Parameter):
            __torch_dispatch__ = sm_uninit

        flags_u, _, td_u = jt.core._tensor_type_dispatch_flags(WrappedUninitTD)
        self.assertEqual(td_u, HOOK_DYNAMIC)
        self.assertEqual(flags_u & TTF_TD_WRAPPED, TTF_TD_WRAPPED)

        sm_uninit.__init__(None)
        flags_u2, _, td_u2 = jt.core._tensor_type_dispatch_flags(WrappedUninitTD)
        self.assertEqual(td_u2, HOOK_DISABLED)
        self.assertEqual(flags_u2 & TTF_TD_WRAPPED, TTF_TD_WRAPPED)

        sm_uninit.__init__(lambda f, t, a=(), k=None: f(*a, **(k or {})))
        _, _, td_u3 = jt.core._tensor_type_dispatch_flags(WrappedUninitTD)
        self.assertEqual(td_u3, HOOK_ACTIVE_STATIC)

    def test_heap_type_collection_and_no_leaks(self):
        refs = []
        for i in range(96):
            if i % 2 == 0:
                cls = type(f"TransientPlain_{i}", (nn.Parameter,), {})
                expected_tf = HOOK_DISABLED
            else:
                cls = type(
                    f"TransientActive_{i}",
                    (nn.Parameter,),
                    {"__torch_function__": staticmethod(lambda f, t, a=(), k=None: f(*a, **(k or {})))},
                )
                expected_tf = HOOK_ACTIVE_STATIC
            _, tf_kind, td_kind = jt.core._tensor_type_dispatch_flags(cls)
            self.assertEqual(tf_kind, expected_tf)
            self.assertEqual(td_kind, HOOK_ABSENT)
            refs.append(weakref.ref(cls))
            del cls
        gc.collect()
        alive = sum(1 for r in refs if r() is not None)
        self.assertEqual(alive, 0, f"Dispatch cache leaked {alive} transient subclasses")

    def test_live_sentinel_and_canonical_tensor_tf_revalidation(self):
        # 1) Replacing and restoring _api_c_mod__disabled_torch_function_impl must
        #    revalidate BOTH wrapped staticmethod (nn.Parameter) AND direct-assigned
        #    (unwrapped) sentinel subclasses without cache-history dependence.
        orig_sentinel = cuda_api._api_c_mod__disabled_torch_function_impl

        class DirectSentinelParam(nn.Parameter):
            __torch_function__ = orig_sentinel

        try:
            self.assertEqual(jt.core._tensor_type_dispatch_flags(nn.Parameter)[1], HOOK_DISABLED)
            self.assertEqual(jt.core._tensor_type_dispatch_flags(DirectSentinelParam)[1], HOOK_DISABLED)
            cuda_api._api_c_mod__disabled_torch_function_impl = lambda *a, **kw: None
            self.assertEqual(jt.core._tensor_type_dispatch_flags(nn.Parameter)[1], HOOK_ACTIVE_STATIC)
            d_flags, d_tf, _ = jt.core._tensor_type_dispatch_flags(DirectSentinelParam)
            self.assertEqual(d_tf, HOOK_ACTIVE_STATIC)
            self.assertEqual(d_flags & TTF_TF_USES_SENTINEL, TTF_TF_USES_SENTINEL)
        finally:
            cuda_api._api_c_mod__disabled_torch_function_impl = orig_sentinel
        self.assertEqual(jt.core._tensor_type_dispatch_flags(nn.Parameter)[1], HOOK_DISABLED)
        self.assertEqual(jt.core._tensor_type_dispatch_flags(DirectSentinelParam)[1], HOOK_DISABLED)

        # 2) Replacing subclass_support._tensor_torch_function must immediately
        #    demote cached Tensor CanonicalTensorDefault to ActiveStatic.
        orig_tensor_tf = subclass_support._tensor_torch_function
        try:
            self.assertEqual(jt.core._tensor_type_dispatch_flags(torch.Tensor)[1], HOOK_CANONICAL_TENSOR_DEFAULT)
            subclass_support._tensor_torch_function = lambda *a, **kw: None
            self.assertEqual(jt.core._tensor_type_dispatch_flags(torch.Tensor)[1], HOOK_ACTIVE_STATIC)
        finally:
            subclass_support._tensor_torch_function = orig_tensor_tf
        self.assertEqual(jt.core._tensor_type_dispatch_flags(torch.Tensor)[1], HOOK_CANONICAL_TENSOR_DEFAULT)

        # 3) Invalidation smoke test: explicit policy epoch bump clears cached slots
        #    and fresh classification preserves canonical hook kinds.
        jt.core._invalidate_frontend_policies()
        self.assertEqual(jt.core._tensor_type_dispatch_flags(torch.Tensor)[1], HOOK_CANONICAL_TENSOR_DEFAULT)
        self.assertEqual(jt.core._tensor_type_dispatch_flags(nn.Parameter)[1], HOOK_DISABLED)

    def test_classmethod_inplace_reinit_and_staticmethod_none_td(self):
        class CallableObj:
            def __call__(self, *args, **kwargs):
                return None

        # P2-2: in-place classmethod.__init__ transitions on __torch_function__
        cm = classmethod(lambda cls, f, t, a=(), k=None: f(*a, **(k or {})))

        class CMParam(nn.Parameter):
            __torch_function__ = cm

        flags1, tf1, _ = jt.core._tensor_type_dispatch_flags(CMParam)
        self.assertEqual(tf1, HOOK_ACTIVE_STATIC)
        self.assertEqual(flags1 & TTF_TF_WRAPPED, TTF_TF_WRAPPED)

        cm.__init__(CallableObj())
        flags2, tf2, _ = jt.core._tensor_type_dispatch_flags(CMParam)
        self.assertEqual(tf2, HOOK_DYNAMIC)
        self.assertEqual(flags2 & TTF_TF_WRAPPED, TTF_TF_WRAPPED)

        cm.__init__(lambda cls, f, t, a=(), k=None: None)
        flags3, tf3, _ = jt.core._tensor_type_dispatch_flags(CMParam)
        self.assertEqual(tf3, HOOK_ACTIVE_STATIC)
        self.assertEqual(flags3 & TTF_TF_WRAPPED, TTF_TF_WRAPPED)

        # P2-3: staticmethod(None) on __torch_dispatch__ matches Python's resolved None
        class StaticNoneTDParam(nn.Parameter):
            __torch_dispatch__ = staticmethod(None)

        flags_td, _, td_kind = jt.core._tensor_type_dispatch_flags(StaticNoneTDParam)
        self.assertEqual(td_kind, HOOK_DISABLED)
        self.assertEqual(flags_td & TTF_TD_WRAPPED, TTF_TD_WRAPPED)

    def test_reentrant_colliding_key_mutation_does_not_publish_stale_cache(self):
        # P1-2b: Insert collider BEFORE target key while disarmed, then restore
        # target key and arm immediately before classification so mutation fires
        # strictly inside the classifier's dict lookup (verified by timing asserts).
        target_key = "_tensor_torch_function"
        target_hash = hash(target_key)
        mod_dict = subclass_support.__dict__
        orig_target_val = mod_dict[target_key]
        orig_raw_tf = torch.Tensor.__dict__["__torch_function__"]
        orig_sentinel = cuda_api._api_c_mod__disabled_torch_function_impl
        had_orig_td = "__torch_dispatch__" in torch.Tensor.__dict__
        orig_td = torch.Tensor.__dict__.get("__torch_dispatch__")

        state = {"armed": False, "fired": False, "action": "install_td"}

        class CollidingMutator:
            def __hash__(self):
                return target_hash

            def __eq__(self, other):
                if state["armed"] and other == target_key and not state["fired"]:
                    state["fired"] = True
                    if state["action"] == "install_td":
                        torch.Tensor.__torch_dispatch__ = classmethod(
                            lambda cls, func, types, args=(), kwargs=None: func(*args, **(kwargs or {}))
                        )
                    elif state["action"] == "swap_sentinel":
                        cuda_api._api_c_mod__disabled_torch_function_impl = lambda *a, **kw: None
                return False

        collider = CollidingMutator()

        def _install_disarmed_collider():
            state["armed"] = False
            state["fired"] = False
            mod_dict.pop(collider, None)
            mod_dict.pop(target_key, None)
            mod_dict[collider] = 1
            mod_dict[target_key] = orig_target_val
            self.assertFalse(state["fired"], "collider must not fire during dict setup")

        def _restore_tensor_td():
            if had_orig_td:
                torch.Tensor.__torch_dispatch__ = orig_td
            elif "__torch_dispatch__" in torch.Tensor.__dict__:
                delattr(torch.Tensor, "__torch_dispatch__")

        try:
            # 1) Cold cache miss path: collider fires inside _tensor_torch_function lookup
            state["action"] = "install_td"
            jt.core._invalidate_frontend_policies()
            _install_disarmed_collider()
            state["armed"] = True
            self.assertFalse(state["fired"])
            _, _, td_cold = jt.core._tensor_type_dispatch_flags(torch.Tensor)
            self.assertTrue(state["fired"], "collider must fire during cold classification")
            self.assertEqual(td_cold, HOOK_ACTIVE_STATIC)
            _, _, td_after_cold = jt.core._tensor_type_dispatch_flags(torch.Tensor)
            self.assertEqual(td_after_cold, HOOK_ACTIVE_STATIC)

            # 2) Warm cache hit revalidation path: populate warm cache first, then arm
            state["armed"] = False
            mod_dict.pop(collider, None)
            _restore_tensor_td()
            _, tf_warm0, td_warm0 = jt.core._tensor_type_dispatch_flags(torch.Tensor)
            self.assertEqual(tf_warm0, HOOK_CANONICAL_TENSOR_DEFAULT)
            self.assertEqual(td_warm0, HOOK_ABSENT)

            _install_disarmed_collider()
            state["armed"] = True
            self.assertFalse(state["fired"])
            _, _, td_warm1 = jt.core._tensor_type_dispatch_flags(torch.Tensor)
            self.assertTrue(state["fired"], "collider must fire during warm revalidation")
            self.assertEqual(td_warm1, HOOK_ACTIVE_STATIC)
            _, _, td_warm2 = jt.core._tensor_type_dispatch_flags(torch.Tensor)
            self.assertEqual(td_warm2, HOOK_ACTIVE_STATIC)

            # 3) P1-2a: When canonical Tensor has staticmethod(disabled), classifying it
            #    must NOT touch _tensor_torch_function at all (mutually exclusive lookup),
            #    so a collider on _tensor_torch_function cannot invalidate disabled_tf.
            state["armed"] = False
            mod_dict.pop(collider, None)
            _restore_tensor_td()
            torch.Tensor.__torch_function__ = staticmethod(orig_sentinel)
            state["action"] = "swap_sentinel"
            jt.core._invalidate_frontend_policies()
            _install_disarmed_collider()
            state["armed"] = True
            _, tf_sm_cold, _ = jt.core._tensor_type_dispatch_flags(torch.Tensor)
            self.assertFalse(state["fired"], "staticmethod(disabled) must not look up _tensor_torch_function")
            self.assertEqual(tf_sm_cold, HOOK_DISABLED)
            _, tf_sm_warm, _ = jt.core._tensor_type_dispatch_flags(torch.Tensor)
            self.assertFalse(state["fired"], "warm staticmethod(disabled) must not look up _tensor_torch_function")
            self.assertEqual(tf_sm_warm, HOOK_DISABLED)
        finally:
            state["armed"] = False
            mod_dict.pop(collider, None)
            mod_dict[target_key] = orig_target_val
            cuda_api._api_c_mod__disabled_torch_function_impl = orig_sentinel
            torch.Tensor.__torch_function__ = orig_raw_tf
            _restore_tensor_td()
            jt.core._invalidate_frontend_policies()

class TestFastPathHitGuards(unittest.TestCase):
    def tearDown(self):
        gc.collect()
        jt.gc()

    def test_linear_native_route_hits_without_python_fallback_cuda(self):
        if not _is_cuda_backend():
            self.skipTest("direct C++ linear GEMM fast path is CUDA-specific")

        from jittor.backends.cuda.kernels.cublas import lt_linear_cuda as _lt_lin
        from jittor.nn.functional import matrix as _jt_matrix

        fallback_calls = []

        def fallback_trap(*args, **kwargs):
            fallback_calls.append((args, kwargs))
            raise AssertionError("F.linear silently fell back to Python for canonical Tensor/Parameter")

        autocast_order = torch_amp._autocast_state.order
        cublas_mm = getattr(_jt_matrix, "_cublas_matmul", None)
        trapped_linear = jt.core._make_fast_linear(
            fallback_trap,
            torch.Tensor,
            nn.Parameter,
            autocast_order,
            cublas_mm,
            getattr(_lt_lin, "_HEADER", None),
            getattr(_lt_lin, "_source", None),
        )

        # 1) Canonical FP32 with bias (grad + no_grad) and BF16 without bias (grad + no_grad)
        for dt, with_bias, shape, use_no_grad, tol in (
            (torch.float32, True, (8, 32, 16), False, 1e-4),
            (torch.float32, True, (8, 32, 16), True, 1e-4),
            (torch.bfloat16, False, (8, 32, 16), False, 3e-2),
            (torch.bfloat16, False, (8, 32, 16), True, 3e-2),
            (torch.bfloat16, True, (8, 32, 16), False, 3e-2),
            (torch.bfloat16, True, (32, 512, 512), True, 5e-2),
        ):
            m, k, n = shape
            x = torch.randn(m, k, device="cuda", dtype=dt) * 0.1
            w = nn.Parameter(torch.randn(n, k, device="cuda", dtype=dt) * 0.1)
            b = nn.Parameter(torch.randn(n, device="cuda", dtype=dt) * 0.1) if with_bias else None
            jt.sync_all(True)

            if use_no_grad:
                with torch.no_grad():
                    out = trapped_linear(x, w, b) if with_bias else trapped_linear(x, w)
            else:
                out = trapped_linear(x, w, b) if with_bias else trapped_linear(x, w)
            jt.sync_all(True)
            self.assertEqual(
                len(fallback_calls),
                0,
                f"F.linear fell back for dt={dt}, with_bias={with_bias}, shape={shape}, no_grad={use_no_grad}",
            )
            ref = x.float().cpu().numpy() @ w.float().cpu().numpy().T
            if with_bias:
                ref = ref + b.float().cpu().numpy()
            max_diff = float(np.max(np.abs(out.float().cpu().numpy() - ref)))
            self.assertLessEqual(max_diff, tol)

        # 2) Positive control: a __torch_dispatch__ Parameter subclass MUST hit fallback_trap
        class TDParam(nn.Parameter):
            @classmethod
            def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
                return func(*args, **(kwargs or {}))

        x = torch.randn(8, 32, device="cuda", dtype=torch.float32)
        w_td = TDParam(torch.randn(16, 32, device="cuda", dtype=torch.float32))
        with self.assertRaisesRegex(AssertionError, "silently fell back"):
            trapped_linear(x, w_td)
        self.assertEqual(len(fallback_calls), 1)

        # 3) Static __torch_function__ Parameter subclass hits C++ Path 1 trampoline
        #    without calling fallback_trap, and hits direct GEMM when TF is disabled.
        tf_hits = []

        class StaticTFParam(nn.Parameter):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                tf_hits.append(func)
                return super().__torch_function__(func, types, args, kwargs)

        w_tf = StaticTFParam(torch.randn(16, 32, device="cuda", dtype=torch.float32) * 0.1)
        tf_hits.clear()
        fallback_calls.clear()
        out_tf = trapped_linear(x, w_tf)
        jt.sync_all(True)
        self.assertEqual(len(tf_hits), 1)
        self.assertEqual(len(fallback_calls), 0)
        ref_tf = x.float().cpu().numpy() @ w_tf.float().cpu().numpy().T
        self.assertLessEqual(float(np.max(np.abs(out_tf.float().cpu().numpy() - ref_tf))), 1e-4)

        # 4) P2-1: Verify the publicly installed `F.linear` is C++ fastcall,
        #    accurate, and passes public `F.linear` identity to participating hooks.
        self.assertIn("builtin_function_or_method", type(F.linear).__name__)
        tf_hits.clear()
        out_pub = F.linear(x, w_tf)
        jt.sync_all(True)
        self.assertEqual(len(tf_hits), 1)
        self.assertIs(tf_hits[0], F.linear)
        self.assertLessEqual(float(np.max(np.abs(out_pub.float().cpu().numpy() - ref_tf))), 1e-4)

    def test_exact_tensor_patched_torch_function_invoked_by_public_linear(self):
        # P1-3: CPU-capable guard verifying that monkey-patching exact
        # torch.Tensor.__torch_function__ is respected by public F.linear (Path 3).
        orig_raw_tf = torch.Tensor.__dict__["__torch_function__"]
        calls = []

        @classmethod
        def custom_tensor_tf(cls, func, types, args=(), kwargs=None):
            calls.append(func)
            return orig_raw_tf.__get__(None, cls)(func, types, args, kwargs)

        x = torch.randn(4, 8, dtype=torch.float32) * 0.1
        w = nn.Parameter(torch.randn(6, 8, dtype=torch.float32) * 0.1)
        ref = x.numpy() @ w.detach().numpy().T
        try:
            torch.Tensor.__torch_function__ = custom_tensor_tf
            _, tf_kind, _ = jt.core._tensor_type_dispatch_flags(torch.Tensor)
            self.assertEqual(tf_kind, HOOK_ACTIVE_STATIC)
            calls.clear()
            out = F.linear(x, w)
            jt.sync_all(True)
            self.assertEqual(len(calls), 1)
            self.assertIs(calls[0], F.linear)
            self.assertLessEqual(float(np.max(np.abs(out.detach().numpy() - ref))), 1e-4)
        finally:
            torch.Tensor.__torch_function__ = orig_raw_tf
            jt.core._invalidate_frontend_policies()
        self.assertEqual(
            jt.core._tensor_type_dispatch_flags(torch.Tensor)[1],
            HOOK_CANONICAL_TENSOR_DEFAULT,
        )

    def test_matmul_and_bmm_native_route_hits_without_python_fallback(self):
        if not _is_cuda_or_acl():
            self.skipTest("native fast_matmul_dispatch is restricted to CUDA/ACL backends")

        class TDParam(nn.Parameter):
            @classmethod
            def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
                return func(*args, **(kwargs or {}))

        dev = "cuda"
        a = torch.randn(16, 32, device=dev, dtype=torch.float32) * 0.25
        b = nn.Parameter(torch.randn(32, 24, device=dev, dtype=torch.float32) * 0.25)
        b_td = TDParam(torch.randn(32, 24, device=dev, dtype=torch.float32) * 0.25)
        ba = torch.randn(4, 16, 32, device=dev, dtype=torch.float32) * 0.25
        bb = torch.randn(4, 32, 24, device=dev, dtype=torch.float32) * 0.25
        jt.sync_all(True)

        # 1) Direct C++ NativeOperation.__call__ dispatch for torch.matmul & torch.bmm
        orig_get_ctx = native_api.get_install_context
        trap_hits = []

        def fallback_ctx_trap(mod):
            trap_hits.append("python_fallback")
            raise AssertionError("torch.matmul/bmm silently fell back to Python NativeOperation.__call__")

        native_api.get_install_context = fallback_ctx_trap
        try:
            with torch.no_grad():
                out_mm = torch.matmul(a, b)
                out_bmm = torch.bmm(ba, bb)
            jt.sync_all(True)
            self.assertEqual(trap_hits, [])
            ref_mm = a.cpu().numpy() @ b.cpu().numpy()
            ref_bmm = ba.cpu().numpy() @ bb.cpu().numpy()
            self.assertLessEqual(float(np.max(np.abs(out_mm.cpu().numpy() - ref_mm))), 1e-3)
            self.assertLessEqual(float(np.max(np.abs(out_bmm.cpu().numpy() - ref_bmm))), 1e-3)

            # Positive control: a __torch_dispatch__ subclass MUST fall back to Python
            with torch.no_grad():
                with self.assertRaisesRegex(AssertionError, "silently fell back"):
                    torch.matmul(a, b_td)
            self.assertEqual(trap_hits, ["python_fallback"])
        finally:
            native_api.get_install_context = orig_get_ctx

        # 2) Direct C++ Tensor.__matmul__ (`a @ b`) without mutating C++ global state
        orig_prepare_mm = method_api._prepare_matmul_operands
        tmm_fallbacks = []

        def tmm_fallback_guard(lhs, rhs):
            tmm_fallbacks.append((type(lhs), type(rhs)))
            raise AssertionError("Tensor.__matmul__ silently fell back to Python")

        method_api._prepare_matmul_operands = tmm_fallback_guard
        try:
            with torch.no_grad():
                out_at = a @ b
            jt.sync_all(True)
            self.assertEqual(tmm_fallbacks, [])
            self.assertLessEqual(float(np.max(np.abs(out_at.cpu().numpy() - ref_mm))), 1e-3)

            with torch.no_grad():
                with self.assertRaisesRegex(AssertionError, "silently fell back"):
                    _ = a @ b_td
            self.assertEqual(len(tmm_fallbacks), 1)
        finally:
            method_api._prepare_matmul_operands = orig_prepare_mm

    def test_adamw_pack_and_module_param_collection_hit_native_paths(self):
        # 1) Canonical nn.Module + nn.Sequential recursive parameter collection
        #    with shared-parameter deduplication MUST hit native C++ collector.
        shared = nn.Parameter(torch.randn(4, 4))

        class TinyBlock(nn.Module):
            def __init__(self, shared_w):
                super().__init__()
                self.lin1 = nn.Linear(4, 4)
                self.seq = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 4))
                self.w_a = shared_w
                self.w_b = shared_w

        model = TinyBlock(shared)
        fast_params = model._collect_param_vars_fast(recurse=True)
        self.assertIsNotNone(fast_params, "_try_collect_module_params silently fell back to None")
        if isinstance(fast_params, tuple):
            fast_list = fast_params[0]
        else:
            fast_list = fast_params
        # Deduplication: shared parameter appears exactly once
        self.assertEqual(sum(1 for p in fast_list if p is shared), 1)
        self.assertEqual(len(fast_list), 7)  # 3 * (weight, bias) + 1 shared
        self.assertEqual([id(p) for p in fast_list], [id(p) for p in model.parameters()])

        # 2) Canonical AdamW batch update packing MUST hit native C++ on all backends
        frontend = optimizer_adam.get_install_context(jt).target_namespace
        canonical_types = (jt.Var, frontend.Tensor, frontend.nn.Parameter)
        p = nn.Parameter(torch.randn(8, requires_grad=True))
        m, v, g = [torch.zeros(8) for _ in range(3)]
        packed = jt.core._try_pack_optimizer_updates(
            [(p, m, v, g, 0)],
            [(torch.ones(8), torch.ones(8), torch.ones(8))],
            canonical_types,
            method_api._optimizer_update,
            optimizer_adam._BATCH_UPDATE_PROTOCOL,
        )
        self.assertIsNotNone(packed, "_try_pack_optimizer_updates silently fell back to None")

        # Integration check: full AdamW step updates parameter cleanly
        before = p.detach().cpu().numpy().copy()
        opt = torch.optim.AdamW([p], lr=1e-2)
        p.grad = torch.ones(8)
        opt.step()
        jt.sync_all(True)
        self.assertGreater(float(np.max(np.abs(p.detach().cpu().numpy() - before))), 1e-4)

    def test_adamw_entries_collection_hits_native_path_cuda(self):
        if not _is_cuda_backend():
            self.skipTest("native _try_optimizer_adam_entries requires CUDA backend")

        frontend = optimizer_adam.get_install_context(jt).target_namespace
        p = nn.Parameter(torch.randn(8, device="cuda", requires_grad=True))
        opt = torch.optim.AdamW([p], lr=1e-2, fused=True)
        p.grad = torch.ones(8, device="cuda")
        opt.step()
        p.grad = torch.ones(8, device="cuda")
        pg = opt.param_groups[0]
        entries = jt.core._try_optimizer_adam_entries(
            pg, pg["grads"], pg["_torch_steps"],
            (jt.core.Var, frontend.Tensor, frontend.nn.Parameter),
            optimizer_adam._ADAM_METADATA_PROTOCOL,
            False,
        )
        self.assertIsNotNone(entries, "_try_optimizer_adam_entries silently fell back to None")
        self.assertEqual(len(entries), 1)
        self.assertIs(entries[0][0], p)


if __name__ == "__main__":
    unittest.main()
