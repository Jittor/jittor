"""Tests for public torch.library registry introspection and atomic fragment registration."""

import pickle
import pytest
import torch

from jittor.compat.torch import library as lib_mod
from jittor.compat.torch.fidelity import fidelity_of
from jittor.compat.transaction import (
    TransactionConflict,
    release_runtime_hooks,
    runtime_hook,
)


def test_public_registry_api_identity_pickle_and_fidelity():
    for name in ("has_registered_op", "registered_ops", "register_fragment"):
        obj = getattr(torch.library, name)
        assert obj is getattr(lib_mod, name)
        assert obj.__module__ == lib_mod.__name__
        assert "<locals>" not in obj.__qualname__
        assert pickle.loads(pickle.dumps(obj)) is obj
        assert fidelity_of("torch.library." + name).implementation is obj
    lib = torch.library.Library("registry_prop_test", "FRAGMENT")
    assert lib.is_transactional is True


def test_has_registered_op_and_registered_ops_are_pure_and_non_mutating():
    ns_name = "jittor_pure_query_ns"
    assert ns_name not in vars(torch.ops)["_namespaces"]
    assert torch.library.has_registered_op(ns_name, "missing") is False
    assert torch.library.has_registered_op(ns_name + "::missing") is False
    assert torch.library.registered_ops(ns_name) == ()
    # Querying an unknown namespace must not lazily materialize it
    assert ns_name not in vars(torch.ops)["_namespaces"]

    # Querying torch.ops.aten for unregistered names must not treat lazy proxies as registered
    assert torch.library.has_registered_op("aten", "nonexistent_probe_op_xyz") is False
    assert torch.library.has_registered_op("aten::nonexistent_probe_op_xyz") is False

    # Validation errors
    for bad in ("no_colon", "a::b::c", "::op", "ns::", ""):
        with pytest.raises(ValueError):
            torch.library.has_registered_op(bad)
    with pytest.raises(ValueError):
        torch.library.has_registered_op("a::b", "c")
    with pytest.raises(ValueError):
        torch.library.has_registered_op("ns", "a::b")
    with pytest.raises(TypeError):
        torch.library.has_registered_op(123)
    with pytest.raises(TypeError):
        torch.library.registered_ops(123)
    with pytest.raises(ValueError):
        torch.library.registered_ops("a::b")


def test_register_fragment_atomic_conflict_and_rollback():
    ns_name = "jittor_frag_atomic_ns"
    assert torch.library.registered_ops(ns_name) == ()

    # Empty batch is a pure no-op and does not create an empty namespace
    assert torch.library.register_fragment(ns_name, ()) == ()
    assert ns_name not in vars(torch.ops)["_namespaces"]

    # Validation errors leave no trace
    with pytest.raises(ValueError, match="does not match entry name"):
        torch.library.register_fragment(
            ns_name, [("foo", "bar(Tensor x) -> Tensor", lambda x: x)]
        )
    with pytest.raises(ValueError, match="does not match fragment namespace"):
        torch.library.register_fragment(
            ns_name, [("foo", "other_ns::foo(Tensor x) -> Tensor", lambda x: x)]
        )
    with pytest.raises(ValueError, match="duplicate operator"):
        torch.library.register_fragment(
            ns_name,
            [
                ("foo", "foo(Tensor x) -> Tensor", lambda x: x),
                ("foo", "foo(Tensor x) -> Tensor", lambda x: x),
            ],
        )
    with pytest.raises(TypeError, match="callable"):
        torch.library.register_fragment(
            ns_name, [("foo", "foo(Tensor x) -> Tensor", 123)]
        )
    with pytest.raises(TypeError):
        torch.library.register_fragment(ns_name, "not-triples")
    assert ns_name not in vars(torch.ops)["_namespaces"]

    # Successful multi-op registration (including qualified matching schema prefix)
    names = torch.library.register_fragment(
        ns_name,
        [
            ("add1", "add1(Tensor x) -> Tensor", lambda x: x + 1),
            ("mul2", ns_name + "::mul2(Tensor x) -> Tensor", lambda x: x * 2),
        ],
    )
    assert names == ("add1", "mul2")
    assert torch.library.has_registered_op(ns_name, "add1") is True
    assert torch.library.has_registered_op(ns_name + "::mul2") is True
    assert torch.library.registered_ops(ns_name) == ("add1", "mul2")
    assert getattr(torch.ops, ns_name).mul2._schema == ns_name + "::mul2(Tensor x) -> Tensor"
    x = torch.tensor([3.0], device="cpu")
    assert getattr(torch.ops, ns_name).add1(x).numpy().tolist() == [4.0]
    assert getattr(torch.ops, ns_name).mul2(x).numpy().tolist() == [6.0]

    # Conflict on any op in batch raises TransactionConflict with zero partial writes
    with pytest.raises(TransactionConflict, match="custom conflict"):
        torch.library.register_fragment(
            ns_name,
            [
                ("brand_new", "brand_new(Tensor x) -> Tensor", lambda x: x),
                ("add1", "add1(Tensor x) -> Tensor", lambda x: x + 99),
            ],
            conflict_message="custom conflict",
        )
    assert torch.library.has_registered_op(ns_name, "brand_new") is False
    assert torch.library.registered_ops(ns_name) == ("add1", "mul2")

    # Mid-batch failure under allow_existing=True rolls back earlier new ops atomically
    orig_add1_schema = getattr(torch.ops, ns_name).add1._schema
    with pytest.raises(RuntimeError, match="already has an implementation"):
        torch.library.register_fragment(
            ns_name,
            [
                ("temp_op", "temp_op(Tensor x) -> Tensor", lambda x: x),
                ("add1", "add1(Tensor x) -> Tensor", lambda x: x + 2),
            ],
            allow_existing=True,
        )
    assert torch.library.has_registered_op(ns_name, "temp_op") is False
    assert getattr(torch.ops, ns_name).add1._schema == orig_add1_schema
    assert getattr(torch.ops, ns_name).add1(x).numpy().tolist() == [4.0]


def test_register_fragment_participates_in_enclosing_runtime_hook():
    owner = "jittor-frag-runtime-hook-test"
    ns_name = "jittor_frag_hook_ns"
    assert torch.library.registered_ops(ns_name) == ()

    try:
        with runtime_hook(owner):
            names = torch.library.register_fragment(
                ns_name,
                [
                    ("sub1", "sub1(Tensor x) -> Tensor", lambda x: x - 1),
                    ("neg", "neg(Tensor x) -> Tensor", lambda x: -x),
                ],
            )
            assert names == ("sub1", "neg")
            assert torch.library.registered_ops(ns_name) == ("neg", "sub1")
        assert torch.library.has_registered_op(ns_name, "sub1") is True
        assert torch.library.has_registered_op(ns_name, "neg") is True
    finally:
        release_runtime_hooks(owner)

    assert torch.library.has_registered_op(ns_name, "sub1") is False
    assert torch.library.has_registered_op(ns_name, "neg") is False
    assert torch.library.registered_ops(ns_name) == ()
    assert ns_name not in vars(torch.ops)["_namespaces"]

    # Enclosing runtime_hook exception also rolls back adopted fragment
    with pytest.raises(RuntimeError, match="boom"):
        with runtime_hook(owner + "-fail"):
            torch.library.register_fragment(
                ns_name,
                [("ephemeral", "ephemeral(Tensor x) -> Tensor", lambda x: x)],
            )
            assert torch.library.has_registered_op(ns_name, "ephemeral") is True
            raise RuntimeError("boom")
    assert torch.library.has_registered_op(ns_name, "ephemeral") is False
    assert ns_name not in vars(torch.ops)["_namespaces"]


def test_register_fragment_multi_owner_schema_validation_and_adoption_safety():
    import threading
    from unittest import mock
    import torch
    from jittor.compat.transaction import (
        InstallTransaction,
        release_runtime_hooks,
        runtime_hook,
    )

    ns_multi = "jittor_frag_multi_owner_ns"
    owner_a = "test-frag-owner-a"
    owner_b = "test-frag-owner-b"
    try:
        with runtime_hook(owner_a):
            torch.library.register_fragment(
                ns_multi,
                [("op_a", "op_a(Tensor x) -> Tensor", lambda x: x + 1)],
            )
        with runtime_hook(owner_b):
            torch.library.register_fragment(
                ns_multi,
                [("op_b", "op_b(Tensor x) -> Tensor", lambda x: x + 2)],
            )
        # Releasing owner_a must NOT delete owner_b's operator in the shared namespace
        release_runtime_hooks(owner_a)
        assert torch.library.has_registered_op(ns_multi, "op_a") is False
        assert torch.library.has_registered_op(ns_multi, "op_b") is True
        assert torch.library.registered_ops(ns_multi) == ("op_b",)
        assert getattr(torch.ops, ns_multi).op_b(10) == 12
    finally:
        release_runtime_hooks(owner_a)
        release_runtime_hooks(owner_b)
    assert torch.library.registered_ops(ns_multi) == ()

    # allow_existing=True must reject conflicting schemas and preserve existing tags
    ns_schema = "jittor_frag_schema_ns"
    owner_s = "test-frag-schema-owner"
    try:
        with runtime_hook(owner_s):
            lib = torch.library.Library(ns_schema, "FRAGMENT", dispatch_key="CPU")
            lib.define("keep(Tensor x) -> Tensor", tags=(torch.Tag.pointwise,))
            lib.impl("keep", lambda x: x)
            orig_tags = getattr(torch.ops, ns_schema).keep.tags
            with pytest.raises(RuntimeError, match="does not match existing schema"):
                torch.library.register_fragment(
                    ns_schema,
                    [("keep", "keep(Tensor x, int n) -> Tensor", lambda x, n: x)],
                    allow_existing=True,
                    dispatch_key="CUDA",
                )
            assert getattr(torch.ops, ns_schema).keep._schema == "%s::keep(Tensor x) -> Tensor" % ns_schema
            assert getattr(torch.ops, ns_schema).keep.tags == orig_tags
            # Matching schema on a new dispatch key succeeds and preserves tags
            torch.library.register_fragment(
                ns_schema,
                [("keep", "keep(Tensor x) -> Tensor", lambda x: x)],
                allow_existing=True,
                dispatch_key="CUDA",
            )
            assert getattr(torch.ops, ns_schema).keep.tags == orig_tags
    finally:
        release_runtime_hooks(owner_s)

    # Strict identifier, reserved-name, schema, and dispatch_key validation
    for bad_ns in ("a:", "a b", "load_library", "get_or_create", "__dunder__"):
        with pytest.raises(ValueError):
            torch.library.register_fragment(bad_ns, [("ok", "ok() -> ()", lambda: None)])
        with pytest.raises(ValueError):
            torch.library.has_registered_op(bad_ns, "ok")
        with pytest.raises(ValueError):
            torch.library.registered_ops(bad_ns)
    for bad_op in ("get_or_create", "a b", "foo:", "__init__"):
        with pytest.raises(ValueError):
            torch.library.register_fragment("valid_ns_check", [(bad_op, "%s() -> ()" % bad_op, lambda: None)])
    for bad_schema in ("foo(", "foo(Tensor x) nonsense", "foo(Tensor x) ->", "foo(Tensor x) -> ("):
        with pytest.raises(ValueError):
            torch.library.register_fragment("valid_ns_check", [("foo", bad_schema, lambda x: x)])
    for bad_key in (" ", "CPU CUDA", "CPU\n"):
        with pytest.raises(ValueError):
            torch.library.register_fragment(
                "valid_ns_check",
                [("foo", "foo() -> ()", lambda: None)],
                dispatch_key=bad_key,
            )

    # Adoption failure (e.g. KeyboardInterrupt or parent error) must roll back cleanly
    ns_adopt = "jittor_frag_adopt_fail_ns"
    owner_adopt = "test-frag-adopt-fail"
    try:
        with pytest.raises(KeyboardInterrupt):
            with runtime_hook(owner_adopt):
                with mock.patch.object(
                    InstallTransaction, "adopt", side_effect=KeyboardInterrupt("abort adopt")
                ):
                    torch.library.register_fragment(
                        ns_adopt,
                        [("leak_check", "leak_check() -> ()", lambda: None)],
                    )
    finally:
        release_runtime_hooks(owner_adopt)
    assert torch.library.has_registered_op(ns_adopt, "leak_check") is False
    assert ns_adopt not in vars(torch.ops)["_namespaces"]

    # Concurrent reader must never observe uncommitted operator from a failing batch
    ns_race = "jittor_frag_race_vis_ns"
    owner_race = "test-frag-race-owner"
    saw_uncommitted = []
    stop = threading.Event()

    def _reader():
        while not stop.is_set():
            try:
                ns_obj = getattr(torch.ops, ns_race)
                if hasattr(ns_obj, "temp_op"):
                    saw_uncommitted.append(True)
            except AttributeError:
                pass

    try:
        with runtime_hook(owner_race):
            torch.library.register_fragment(
                ns_race,
                [("taken_op", "taken_op(Tensor x) -> Tensor", lambda x: x)],
            )
            reader_t = threading.Thread(target=_reader)
            reader_t.start()
            try:
                for _ in range(200):
                    with pytest.raises(RuntimeError, match="already has an implementation"):
                        torch.library.register_fragment(
                            ns_race,
                            [
                                ("temp_op", "temp_op(Tensor x) -> Tensor", lambda x: x),
                                ("taken_op", "taken_op(Tensor x) -> Tensor", lambda x: x),
                            ],
                            allow_existing=True,
                        )
            finally:
                stop.set()
                reader_t.join(timeout=5.0)
            assert saw_uncommitted == []
    finally:
        release_runtime_hooks(owner_race)


def test_register_fragment_multi_owner_op_lifecycle_and_strict_contracts():
    import sys
    import threading
    import time
    import typing
    import torch
    from jittor.compat.transaction import (
        InstallTransaction,
        release_runtime_hooks,
        runtime_hook,
    )

    L = torch.library
    x = torch.tensor([3.0], device="cpu")
    namespaces = vars(torch.ops)["_namespaces"]

    # 1. Multi-owner same operator: releasing hook A preserves hook B & permanent impls
    owner_a = "test-r3-shared-op-a"
    owner_b = "test-r3-shared-op-b"
    ns_shared = "jittor_r3_shared_op_ns"
    try:
        with runtime_hook(owner_a):
            L.register_fragment(
                ns_shared,
                [("f", "f(Tensor x) -> Tensor", lambda v: v + 1)],
            )
        with runtime_hook(owner_b):
            L.register_fragment(
                ns_shared,
                [("f", "f(Tensor x) -> Tensor", lambda v: v + 96)],
                allow_existing=True,
                dispatch_key="CPU",
            )
        assert getattr(torch.ops, ns_shared).f(x).numpy().tolist() == [99.0]
        release_runtime_hooks(owner_a)
        assert L.has_registered_op(ns_shared, "f") is True
        assert L.registered_ops(ns_shared) == ("f",)
        assert getattr(torch.ops, ns_shared).f(x).numpy().tolist() == [99.0]
        release_runtime_hooks(owner_b)
        assert L.has_registered_op(ns_shared, "f") is False
        assert ns_shared not in namespaces
    finally:
        release_runtime_hooks(owner_a)
        release_runtime_hooks(owner_b)

    # 2. A->B and B->A release orders leave zero empty namespaces behind
    for order in (("r3_ns_a", "r3_ns_b"), ("r3_ns_b", "r3_ns_a")):
        before = len(namespaces)
        for i in range(20):
            ns = "jittor_r3_order_%s_%d" % (order[0], i)
            with runtime_hook("r3_ns_a"):
                L.register_fragment(ns, [("op_a", "op_a() -> int", lambda: 1)])
            with runtime_hook("r3_ns_b"):
                L.register_fragment(ns, [("op_b", "op_b() -> int", lambda: 2)])
            for owner in order:
                release_runtime_hooks(owner)
            assert L.registered_ops(ns) == ()
        assert len(namespaces) == before

    # 3. Cached _RegisteredOp reads serialize with active rolling-back runtime_hook
    ns_iso = "jittor_r3_cached_iso_ns"
    owner_iso = "test-r3-iso-base"
    try:
        with runtime_hook(owner_iso):
            L.register_fragment(
                ns_iso,
                [("f", "f(Tensor x) -> Tensor", lambda v: v + 1)],
            )
        op = getattr(torch.ops, ns_iso).f
        ready = threading.Event()

        def _writer():
            try:
                with runtime_hook("test-r3-iso-writer"):
                    L.register_fragment(
                        ns_iso,
                        [
                            ("f", "f(Tensor x) -> Tensor", lambda v: v + 96),
                            ("f.extra", "f.extra(Tensor x) -> Tensor", lambda v: v + 97),
                        ],
                        allow_existing=True,
                        dispatch_key="CPU",
                    )
                    ready.set()
                    time.sleep(0.05)
                    raise ValueError("abort")
            except ValueError:
                pass

        t = threading.Thread(target=_writer)
        t.start()
        assert ready.wait(5.0)
        assert op(x).numpy().tolist() == [4.0]
        assert op.has_kernel_for_dispatch_key("CPU") is False
        assert op.overloads() == ["default"]
        t.join(timeout=5.0)
    finally:
        release_runtime_hooks(owner_iso)

    # 4. Line-by-line KeyboardInterrupt inside InstallTransaction.adopt() rolls back cleanly
    adopt_code = InstallTransaction.adopt.__code__
    for offset in range(1, 16):
        target_ln = adopt_code.co_firstlineno + offset
        ns_int = "jittor_r3_adopt_int_%d" % offset
        fired = [False]

        def _trace(frame, event, arg, _tln=target_ln, _fired=fired):
            if (frame.f_code is adopt_code and event == "line"
                    and frame.f_lineno == _tln and not _fired[0]):
                _fired[0] = True
                raise KeyboardInterrupt("interrupt adopt")
            return _trace

        try:
            with runtime_hook(ns_int):
                try:
                    sys.settrace(_trace)
                    L.register_fragment(ns_int, [("f", "f() -> int", lambda: 7)])
                except KeyboardInterrupt:
                    pass
                finally:
                    sys.settrace(None)
            if fired[0]:
                assert L.registered_ops(ns_int) == ()
                assert ns_int not in namespaces
        finally:
            release_runtime_hooks(ns_int)

    # 5. Schema parser accepts tuple returns & quoted ')' defaults, rejects malformed returns
    def _pair(a: torch.Tensor, sep: str = ")") -> typing.Tuple[torch.Tensor, torch.Tensor]:
        return a, a

    inferred = L.infer_schema(_pair, mutates_args=(), op_name="pair_op")
    owner_sch = "test-r3-schema-owner"
    ns_sch = "jittor_r3_schema_ns"
    try:
        with runtime_hook(owner_sch):
            L.register_fragment(
                ns_sch,
                [
                    ("pair_op", inferred, lambda a, sep=")": (a, a)),
                    ("grouped_topk", "grouped_topk(Tensor x, int k) -> (Tensor, Tensor)", lambda a, k: (a, a)),
                ],
            )
            assert L.has_registered_op(ns_sch, "pair_op") is True
            assert L.has_registered_op(ns_sch, "grouped_topk") is True
    finally:
        release_runtime_hooks(owner_sch)
    for bad_ret in ("Tensor[", "Tensor]", "Tensor,", "Tensor(foo) extra extra", "(Tensor,)"):
        with pytest.raises(ValueError):
            L.register_fragment(ns_sch, [("f", "f(Tensor x) -> " + bad_ret, lambda v: v)])

    # 6. Reserved attributes rejected, canonical dispatch keys enforced, standalone overloads work
    for bad_ns in ("_namespaces", "_base"):
        with pytest.raises(ValueError):
            L.register_fragment(bad_ns, [("f", "f() -> ()", lambda: None)])
    for bad_op in ("_ops", "_namespace", "_namespaces_dict", "_aten_proxies", "f.default", "f.tags", "f.name", "f._lock"):
        with pytest.raises(ValueError):
            L.register_fragment("jittor_r3_res_ns", [(bad_op, bad_op + "() -> ()", lambda: None)])
    with pytest.raises(ValueError):
        L.register_fragment("jittor_r3_dk_ns", [("f", "f() -> ()", lambda: None)], dispatch_key="CPPU")

    owner_solo = "test-r3-solo-owner"
    ns_solo = "jittor_r3_solo_ns"
    try:
        with runtime_hook(owner_solo):
            L.register_fragment(
                ns_solo,
                [("solo.mode", "solo.mode(Tensor x) -> Tensor", lambda v: v + 4)],
            )
            assert L.has_registered_op(ns_solo, "solo") is False
            assert L.has_registered_op(ns_solo, "solo.mode") is True
            packet = getattr(torch.ops, ns_solo).solo
            assert packet.overloads() == ["mode"]
            assert packet.mode(x).numpy().tolist() == [7.0]
            assert packet.mode.overloadpacket.mode(x).numpy().tolist() == [7.0]
    finally:
        release_runtime_hooks(owner_solo)
    assert ns_solo not in namespaces




def test_layered_override_aten_proxy_snapshot_and_autograd_binding():
    """Verify layered overrides, ATen proxy identity/concurrency isolation, and autograd kwarg/schema binding."""
    import sys
    import threading
    import numpy as np
    import jittor as jt
    from jittor.compat.torch import _library_dispatch as dispatch
    from jittor.compat.torch.aten_eager import aten_eager_call
    from jittor.compat import transaction as tx_mod

    L = torch.library
    initial_hooks = set(tx_mod._RUNTIME_HOOKS)

    # 1. Layered impl/autograd overrides and out-of-order release preserve active ownership
    ns_ov = "jittor_layered_ov_ns"
    with runtime_hook("layer_a"):
        L.register_fragment(
            ns_ov,
            [("f", "f(Tensor x) -> Tensor", lambda x: x * 2)],
            dispatch_key="CompositeExplicitAutograd",
        )
        L.register_autograd(ns_ov + "::f", lambda ctx, g: g * 2)
    with runtime_hook("layer_b"):
        lib_b = L.Library(ns_ov, "FRAGMENT")
        lib_b.impl("f", lambda x: x * 3, dispatch_key="CompositeExplicitAutograd", allow_override=True)
        L.register_autograd(ns_ov + "::f", lambda ctx, g: g * 3)

    x_in = jt.array([3.0]).start_grad()
    y_b = getattr(torch.ops, ns_ov).f(x_in)
    assert float(y_b.item()) == 9.0
    assert float(jt.grad(y_b.sum(), x_in).item()) == 3.0

    # Release A while B is active -> conflicts, B remains intact; then release B -> clean uninstall
    with pytest.raises(TransactionConflict):
        release_runtime_hooks("layer_a")
    assert float(getattr(torch.ops, ns_ov).f(x_in).item()) == 9.0
    release_runtime_hooks("layer_b")
    assert not L.has_registered_op(ns_ov, "f")

    # 2. ATen proxy identity and overload registration
    aten_ns = torch.ops.aten
    p_add = aten_ns.add
    assert p_add.Tensor.overloadpacket is p_add
    with runtime_hook("aten_ov"):
        L.register_fragment(
            "aten",
            [("add.custom_ov", "add.custom_ov(Tensor a, Tensor b) -> Tensor", lambda a, b: a * b)],
            dispatch_key="CompositeExplicitAutograd",
        )
        xa, xb = jt.array([7.0]), jt.array([2.0])
        cached_custom = p_add.custom_ov
        assert float(cached_custom(xa, xb).item()) == 14.0
        assert float(p_add.Tensor.overloadpacket.custom_ov(xa, xb).item()) == 14.0
        assert cached_custom.has_kernel_for_dispatch_key("CompositeExplicitAutograd") is True
    release_runtime_hooks("aten_ov")
    assert torch.ops.aten is aten_ns
    # P1-1 regression: released custom ATen overload must NOT fall back to base eager add
    assert cached_custom.has_kernel_for_dispatch_key("CompositeExplicitAutograd") is False
    assert cached_custom.has_kernel_for_dispatch_key("CPU") is False
    with pytest.raises(NotImplementedError, match="add.custom_ov"):
        cached_custom.select_impl((xa, xb))
    with pytest.raises(NotImplementedError, match="add.custom_ov"):
        cached_custom(xa, xb)

    # P1-2 regression: CUDA-only or Meta-only ATen override preserves CPU eager kernel
    xa_cpu = torch.tensor([7.0], device="cpu")
    xb_cpu = torch.tensor([2.0], device="cpu")
    with runtime_hook("aten_cuda_only"):
        lib_aten = L.Library("aten", "IMPL")
        lib_aten.impl("add.Tensor", lambda a, b: a * b, dispatch_key="CUDA")
        assert p_add.Tensor.has_kernel_for_dispatch_key("CUDA") is True
        assert p_add.Tensor.has_kernel_for_dispatch_key("CPU") is True
        assert p_add.Tensor.has_kernel_for_dispatch_key("Meta") is False
        assert float(p_add.Tensor(xa_cpu, xb_cpu).item()) == 9.0
        if torch.cuda.is_available():
            xa_gpu = torch.tensor([7.0], device="cuda")
            xb_gpu = torch.tensor([2.0], device="cuda")
            assert float(p_add.Tensor(xa_gpu, xb_gpu).item()) == 14.0
    release_runtime_hooks("aten_cuda_only")
    with runtime_hook("aten_meta_only"):
        lib_aten_m = L.Library("aten", "IMPL")
        lib_aten_m.impl("add.Tensor", lambda a, b: a * 0, dispatch_key="Meta")
        assert p_add.Tensor.has_kernel_for_dispatch_key("Meta") is True
        assert p_add.Tensor.has_kernel_for_dispatch_key("CPU") is True
        assert float(p_add.Tensor(xa_cpu, xb_cpu).item()) == 9.0
    release_runtime_hooks("aten_meta_only")

    # 3. ATen eager snapshot isolation against uncommitted mutations on torch/functional/Var methods
    x_r = jt.array([7.0, 5.0])
    y_r = jt.array([2.0, 3.0])

    class _AbortRace(Exception):
        pass

    for target_obj, attr_name, handle, call_args, expected in (
        (torch, "add", torch.ops.aten.add.Tensor, (x_r, y_r), [9.0, 8.0]),
        (torch, "select", torch.ops.aten.select.int, (x_r, 0, 1), [5.0]),
        (
            torch.nn.functional,
            "linear",
            torch.ops.aten.linear.default,
            (jt.array([[1.0, 2.0]]), jt.array([[3.0, 4.0]])),
            [[11.0]],
        ),
        (type(x_r), "clone", torch.ops.aten.clone.default, (x_r,), [7.0, 5.0]),
    ):
        for how in ("call", "select_impl"):
            start, ready, end = threading.Event(), threading.Event(), threading.Event()

            def _writer(tobj=target_obj, aname=attr_name, s=start, r=ready, e=end):
                if not s.wait(4):
                    return
                try:
                    with runtime_hook("abort_race") as tx:
                        tx.mutate_attr(tobj, aname, lambda *a, **kw: y_r)
                        r.set()
                        assert e.wait(5)
                        raise _AbortRace
                except _AbortRace:
                    pass

            def _trace(frame, event, arg, s=start, r=ready):
                if event == "call" and frame.f_code == aten_eager_call.__code__:
                    s.set()
                    assert r.wait(4)
                return _trace

            th = threading.Thread(target=_writer)
            th.start()
            fn = handle if how == "call" else handle.select_impl(call_args, {})
            try:
                if how == "select_impl":
                    start.set()
                    assert ready.wait(4)
                else:
                    sys.settrace(_trace)
                obs = fn(*call_args)
            finally:
                sys.settrace(None)
                end.set()
                th.join()
            np.testing.assert_allclose(np.asarray(obs.numpy()).reshape(-1), np.asarray(expected).reshape(-1))
            np.testing.assert_allclose(np.asarray(handle(*call_args).numpy()).reshape(-1), np.asarray(expected).reshape(-1))

    # 4. register_autograd keyword binding on ATen eager & NativeOperation ops
    h_add = torch.ops.aten.add.Tensor
    for mode in ("pos", "keywords", "reversed", "alpha"):
        a = jt.array([7.0]).start_grad()
        b = jt.array([2.0]).start_grad()
        seen = []

        def _setup(ctx, inputs, output, rec=seen):
            rec.append(tuple(float(v.item()) if isinstance(v, jt.Var) else v for v in inputs))

        with runtime_hook("aten_add_kw"):
            L.register_autograd(h_add, lambda ctx, g: (g * 5.0, g * 3.0), setup_context=_setup)
            if mode == "pos":
                out = h_add(a, b)
            elif mode == "keywords":
                out = h_add(input=a, other=b)
            elif mode == "reversed":
                out = h_add(other=b, input=a)
            else:
                out = h_add(a, alpha=1, other=b)
            grads = [float(g.item()) for g in jt.grad(out.sum(), [a, b])]
        release_runtime_hooks("aten_add_kw")
        assert float(out.item()) == 9.0
        assert seen == [(7.0, 2.0, 1, None)]
        assert grads == [5.0, 3.0]

    h_mul = torch.ops.aten.mul.Tensor
    for kw_rev in (False, True):
        a = jt.array([7.0]).start_grad()
        b = jt.array([2.0]).start_grad()
        with runtime_hook("aten_mul_kw"):
            L.register_autograd(h_mul, lambda ctx, g: (g * 5.0, g * 3.0))
            out = h_mul(other=b, input=a) if kw_rev else h_mul(a, b)
            grads = [float(g.item()) for g in jt.grad(out.sum(), [a, b])]
        release_runtime_hooks("aten_mul_kw")
        assert float(out.item()) == 14.0
        assert grads == [5.0, 3.0]

    # 5. Schema with omitted optional middle parameter & concurrent schema release snapshot
    def _gap_fn(*a, **kw):
        return a[0] + (kw["z"] if "z" in kw else a[2])

    with runtime_hook("schema_gap"):
        L.register_fragment(
            "jittor_gap_ns",
            [("f", "f(Tensor x, Tensor? y=None, Tensor? z=None) -> Tensor", _gap_fn)],
            dispatch_key="CompositeExplicitAutograd",
        )
        h_gap = torch.ops.jittor_gap_ns.f
        L.register_autograd(h_gap, lambda ctx, g: (5.0 * g, None, 3.0 * g))
        xg, zg = jt.array([7.0]).start_grad(), jt.array([2.0]).start_grad()
        out_gap = h_gap(x=xg, z=zg)
        assert float(out_gap.item()) == 9.0
        assert [float(v.item()) for v in jt.grad(out_gap.sum(), [xg, zg])] == [5.0, 3.0]
    release_runtime_hooks("schema_gap")

    def _rel_fn(*a, **kw):
        return a[0] + a[1] if a else kw["x"] + kw["y"]

    with runtime_hook("schema_rel"):
        L.register_fragment(
            "jittor_rel_ns",
            [("f", "f(Tensor x, Tensor y) -> Tensor", _rel_fn)],
            dispatch_key="CompositeExplicitAutograd",
        )
        h_rel = torch.ops.jittor_rel_ns.f
        L.register_autograd(h_rel, lambda ctx, g: (5.0 * g, 3.0 * g))

    def _release_trace(frame, event, arg):
        if event == "call" and frame.f_code is dispatch._resolve_sig_info.__code__:
            t = threading.Thread(target=release_runtime_hooks, args=("schema_rel",))
            t.start()
            t.join(5)
            assert not t.is_alive()
        return _release_trace

    xr, yr = jt.array([7.0]).start_grad(), jt.array([2.0]).start_grad()
    try:
        sys.settrace(_release_trace)
        out_rel = h_rel(y=yr, x=xr)
    finally:
        sys.settrace(None)
        release_runtime_hooks("schema_rel")
    assert float(out_rel.item()) == 9.0
    assert [float(v.item()) for v in jt.grad(out_rel.sum(), [xr, yr])] == [5.0, 3.0]
    assert set(tx_mod._RUNTIME_HOOKS) == initial_hooks


def test_schema_quoted_default_omitted_args_and_transaction_acquire_interrupt():
    """Regressions for quoted-paren schema parsing, omitted defaults in setup_context, and tx lock interrupts."""
    import sys
    import threading
    import jittor as jt
    from jittor.compat import transaction as tx_mod

    L = torch.library

    # P1-3 regression: quoted ')' default + omitted middle default + reversed kwargs + setup_context
    seen_setup = []

    def _q_fn(*a, **kw):
        x = a[0] if len(a) > 0 else kw["x"]
        z = kw["z"] if "z" in kw else a[3]
        return x + z

    def _q_setup(ctx, inputs, output):
        seen_setup.append(tuple(float(v.item()) if isinstance(v, jt.Var) else v for v in inputs))

    with runtime_hook("schema_quoted_default"):
        L.register_fragment(
            "jittor_quoted_ns",
            [("f", 'f(Tensor x, Tensor? y=None, str sep=")", Tensor? z=None) -> Tensor', _q_fn)],
            dispatch_key="CompositeExplicitAutograd",
        )
        hq = torch.ops.jittor_quoted_ns.f
        L.register_autograd(
            hq,
            lambda ctx, g: (5.0 * g, None, None, 3.0 * g),
            setup_context=_q_setup,
        )
        xq = jt.array([7.0]).start_grad()
        zq = jt.array([2.0]).start_grad()
        out_q = hq(z=zq, x=xq)
        assert float(out_q.item()) == 9.0
        assert [float(v.item()) for v in jt.grad(out_q.sum(), [xq, zq])] == [5.0, 3.0]
        assert seen_setup == [(7.0, None, ")", 2.0)]
    release_runtime_hooks("schema_quoted_default")

    # P1-4 regression: KeyboardInterrupt at EVERY line of InstallTransaction.acquire() and release()
    # must never leak InstallTransaction._lock or leave stale entries on the thread-local stack.
    def _other_thread_can_lock():
        acquired = [False]
        def _w():
            if tx_mod.InstallTransaction._lock.acquire(timeout=0.5):
                acquired[0] = True
                tx_mod.InstallTransaction._lock.release()
        t = threading.Thread(target=_w)
        t.start()
        t.join(2.0)
        return acquired[0]

    for target_fn in (tx_mod.InstallTransaction._active_gen, tx_mod.InstallTransaction._active_body):
        line_events = []
        def _record(frame, event, arg, _fn=target_fn):
            if frame.f_code is _fn.__code__ and event == "line":
                line_events.append(frame.f_lineno)
            return _record

        tx0 = tx_mod.InstallTransaction("probe-record")
        sys.settrace(_record)
        try:
            with tx0.active():
                pass
        finally:
            sys.settrace(None)
        assert len(line_events) >= 2, f"expected line events in {target_fn.__name__}"

        for target_idx in range(len(line_events)):
            hit = [0]
            def _inject(frame, event, arg, _fn=target_fn, _idx=target_idx):
                if frame.f_code is _fn.__code__ and event == "line":
                    if hit[0] == _idx:
                        hit[0] += 1
                        raise KeyboardInterrupt("injected")
                    hit[0] += 1
                return _inject

            tx = tx_mod.InstallTransaction(f"probe-{target_fn.__name__}-{target_idx}")
            interrupted = False
            sys.settrace(_inject)
            try:
                with tx.active():
                    pass
            except KeyboardInterrupt:
                interrupted = True
            finally:
                sys.settrace(None)
            assert interrupted, f"interrupt did not fire at {target_fn.__name__} idx={target_idx}"
            assert tx_mod.current_transaction() is None, (
                f"leaked active transaction after {target_fn.__name__} interrupt idx={target_idx}"
            )
            assert _other_thread_can_lock(), (
                f"leaked registry lock after {target_fn.__name__} interrupt idx={target_idx}"
            )

def test_aten_rolled_back_generic_allowlist_overload_name_does_not_fallback():
    """P1: Custom overload using another op's allowlisted name (e.g. add.msg) must not fall back after rollback."""
    a = torch.tensor([7.0], device="cpu")
    b = torch.tensor([2.0], device="cpu")
    with runtime_hook("aten_allowlist_rollback"):
        lib = torch.library.Library("aten", "FRAGMENT")
        lib.define("add.msg(Tensor a, Tensor b) -> Tensor")
        lib.impl("add.msg", lambda a, b: a * b, "CPU")
        assert float(torch.ops.aten.add.msg(a, b).item()) == 14.0
        assert torch.ops.aten.add.msg.has_kernel_for_dispatch_key("CPU")
    release_runtime_hooks("aten_allowlist_rollback")
    assert not torch.ops.aten.add.msg.has_kernel_for_dispatch_key("CPU")
    with pytest.raises(NotImplementedError):
        torch.ops.aten.add.msg(a, b)
    with pytest.raises(NotImplementedError):
        torch.ops.aten.add.msg.select_impl((a, b), {})
    # Standard implemented ATen overloads (e.g. add.out, sub.out, sum.dim_IntList) remain supported
    assert "out" in torch.ops.aten.add.overloads()
    assert "out" in torch.ops.aten.sub.overloads()
    assert "dim_IntList" in torch.ops.aten.sum.overloads()
    assert torch.ops.aten.add.out.has_kernel_for_dispatch_key("CPU")
    assert torch.ops.aten.sum.dim_IntList.has_kernel_for_dispatch_key("CPU")
    assert callable(torch.ops.aten.add.out.select_impl((a, b), {}))
    assert callable(torch.ops.aten.sum.dim_IntList.select_impl((a,), {}))
    out_buf = torch.empty_like(a)
    assert float(torch.ops.aten.add.out(a, b, out=out_buf).item()) == 9.0
    assert float(out_buf.item()) == 9.0
    assert float(torch.ops.aten.sub.out(a, b, out=out_buf).item()) == 5.0
    mat = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="cpu")
    assert torch.ops.aten.sum.dim_IntList(mat, [1]).tolist() == [3.0, 7.0]
    # Exact PyTorch ATen overloads: pow.Tensor_Scalar, pow.Tensor_Tensor, any.dims work
    assert "Tensor_Scalar" in torch.ops.aten.pow.overloads()
    assert "Tensor_Tensor" in torch.ops.aten.pow.overloads()
    assert "dims" in torch.ops.aten.any.overloads()
    assert torch.ops.aten.pow.Tensor_Scalar.has_kernel_for_dispatch_key("CPU")
    assert torch.ops.aten.pow.Tensor_Tensor.has_kernel_for_dispatch_key("CPU")
    assert torch.ops.aten.any.dims.has_kernel_for_dispatch_key("CPU")
    assert float(torch.ops.aten.pow.Tensor_Scalar(a, 2.0).item()) == 49.0
    assert float(torch.ops.aten.pow.Tensor_Tensor(a, b).item()) == 49.0
    assert float(torch.ops.aten.pow(a, 2.0).item()) == 49.0
    assert float(torch.ops.aten.pow(a, b).item()) == 49.0
    assert float(torch.ops.aten.add(a, b).item()) == 9.0
    bmat = torch.tensor([[False, True], [False, False]], device="cpu")
    assert torch.ops.aten.any.dims(bmat, [1]).tolist() == [True, False]
    # Nonexistent PyTorch overload add.Tensor_out must not fall back after rollback
    with runtime_hook("aten_add_tensor_out_rollback"):
        lib2 = torch.library.Library("aten", "FRAGMENT")
        lib2.define("add.Tensor_out(Tensor a, Tensor b) -> Tensor")
        lib2.impl("add.Tensor_out", lambda x, y: x - y, "CPU")
        assert float(torch.ops.aten.add.Tensor_out(a, b).item()) == 5.0
    release_runtime_hooks("aten_add_tensor_out_rollback")
    assert "Tensor_out" not in torch.ops.aten.add.overloads()
    assert not torch.ops.aten.add.Tensor_out.has_kernel_for_dispatch_key("CPU")
    with pytest.raises(NotImplementedError):
        torch.ops.aten.add.Tensor_out(a, b)
    with pytest.raises(NotImplementedError):
        torch.ops.aten.add.Tensor_out.select_impl((a, b), {})


def test_nested_transaction_release_and_active_interrupt_safety():
    """P1: Interrupted nested release() and active() preserve parent lock/stack and never leave stale entries."""
    import sys
    import threading
    from jittor.compat.transaction import InstallTransaction, current_transaction

    lock = threading.RLock()

    def other_thread_can_acquire():
        got = []
        def worker():
            ok = lock.acquire(blocking=False)
            got.append(ok)
            if ok:
                lock.release()
        t = threading.Thread(target=worker)
        t.start()
        t.join()
        return got[0]

    def make_tx(name):
        tx = InstallTransaction(name)
        tx._lock = lock
        return tx

    from jittor.compat import transaction as tx_mod
    tx_file = tx_mod.__file__

    def run_line_injections(fn, targets=None, skip_lines=()):
        fn()
        events = []
        def counter(frame, event, arg):
            if (event == "line" and frame.f_code.co_filename == tx_file
                    and (targets is None or frame.f_code.co_name in targets)
                    and (frame.f_code.co_name, frame.f_lineno) not in skip_lines):
                events.append((frame.f_code.co_name, frame.f_lineno))
            return counter
        sys.settrace(counter)
        try:
            fn()
        finally:
            sys.settrace(None)
        assert events
        for idx, (fname, lineno) in enumerate(events):
            seen = [0]
            def tracer(frame, event, arg):
                if (event == "line" and frame.f_code.co_filename == tx_file
                        and (targets is None or frame.f_code.co_name in targets)
                        and (frame.f_code.co_name, frame.f_lineno) not in skip_lines):
                    if seen[0] == idx:
                        seen[0] += 1
                        sys.settrace(None)
                        raise KeyboardInterrupt(f"inject {fname}:{lineno}")
                    seen[0] += 1
                return tracer
            sys.settrace(tracer)
            try:
                with pytest.raises(KeyboardInterrupt):
                    fn()
            finally:
                sys.settrace(None)
            assert current_transaction() is None, f"stack leaked at {fname}:{lineno}"
            assert other_thread_can_acquire(), f"lock leaked at {fname}:{lineno}"

    def nested_active():
        outer = make_tx("outer")
        inner = make_tx("inner")
        with outer.active():
            try:
                with inner.active():
                    assert current_transaction() is inner
            finally:
                assert current_transaction() is outer
                assert not other_thread_can_acquire()

    def reentrant_active():
        tx = make_tx("reentrant")
        with tx.active():
            try:
                with tx.active():
                    assert current_transaction() is tx
            finally:
                assert current_transaction() is tx
                assert not other_thread_can_acquire()

    def nested_manual():
        outer = make_tx("outer")
        inner = make_tx("inner")
        outer.acquire()
        try:
            inner.acquire()
            try:
                assert current_transaction() is inner
            finally:
                inner.release()
                assert current_transaction() is outer
                assert not other_thread_can_acquire()
        finally:
            outer.release()

    # Inject at EVERY single transaction.py line event across active(), reentrant active(),
    # and every protected line of manual acquire()/release() (excluding only CPython 3.11's
    # intrinsic pre-ExceptionTable NOP on release()'s function-entry `try:` line).
    release_try_lineno = InstallTransaction.release.__code__.co_firstlineno + 1
    run_line_injections(nested_active, None)
    run_line_injections(reentrant_active, None)
    run_line_injections(nested_manual, None, skip_lines={("release", release_try_lineno)})

    # Concurrent threads sharing the same InstallTransaction instance serialize cleanly via active()
    shared = make_tx("shared")
    entered = threading.Event()
    proceed = threading.Event()
    errors = []
    order = []

    def t1():
        try:
            with shared.active():
                order.append("t1-enter")
                entered.set()
                assert proceed.wait(2.0)
                order.append("t1-exit")
        except BaseException as exc:
            errors.append(exc)

    def t2():
        try:
            assert entered.wait(2.0)
            with shared.active():
                order.append("t2-enter")
                order.append("t2-exit")
        except BaseException as exc:
            errors.append(exc)

    th1 = threading.Thread(target=t1)
    th2 = threading.Thread(target=t2)
    th1.start()
    th2.start()
    assert entered.wait(2.0)
    proceed.set()
    th1.join(3.0)
    th2.join(3.0)
    assert not th1.is_alive() and not th2.is_alive()
    assert not errors, f"concurrent shared active() errors: {errors}"
    assert order == ["t1-enter", "t1-exit", "t2-enter", "t2-exit"]
    assert current_transaction() is None
    assert other_thread_can_acquire()


def test_aten_packet_dispatch_selects_exact_registered_overload_with_kwargs_out_and_mode():
    """P1: Packet calls must route kwargs, scalar-first pow, out=, and rounding_mode to exact overloads."""
    a = torch.tensor([7.0], device="cpu")
    b = torch.tensor([2.0], device="cpu")
    buf = torch.tensor([-1.0], device="cpu")
    with runtime_hook("aten_packet_overload_routing"):
        lib = torch.library.Library("aten", "IMPL")
        lib.impl("add.Tensor", lambda x, other, alpha=1: torch.tensor([14.0], device="cpu"), "CPU")
        lib.impl("add.Scalar", lambda x, other, alpha=1: torch.tensor([15.0], device="cpu"), "CPU")
        def _add_out(x, other, alpha=1, out=None):
            out.copy_(torch.tensor([16.0], device="cpu"))
            return out
        def _add_scalar_out(x, other, alpha=1, out=None):
            out.copy_(torch.tensor([17.0], device="cpu"))
            return out
        lib.impl("add.out", _add_out, "CPU")
        lib.impl("add.Scalar_out", _add_scalar_out, "CPU")
        lib.impl("pow.Scalar", lambda s, exponent: torch.tensor([111.0], device="cpu"), "CPU")
        lib.impl("pow.Tensor_Tensor", lambda x, exponent: torch.tensor([222.0], device="cpu"), "CPU")
        lib.impl("pow.Tensor_Scalar", lambda x, exponent: torch.tensor([333.0], device="cpu"), "CPU")
        lib.impl("div.Tensor", lambda x, other: torch.tensor([401.0], device="cpu"), "CPU")
        lib.impl("div.Tensor_mode", lambda x, other, rounding_mode=None: torch.tensor([402.0], device="cpu"), "CPU")
        lib.impl("div.Scalar_mode", lambda x, other, rounding_mode=None: torch.tensor([403.0], device="cpu"), "CPU")

        assert float(torch.ops.aten.add(a, b).item()) == 14.0
        assert float(torch.ops.aten.add(a, other=b).item()) == 14.0
        assert float(torch.ops.aten.add(a, 2.0).item()) == 15.0
        assert float(torch.ops.aten.add(a, other=2.0).item()) == 15.0
        res_out = torch.ops.aten.add(a, b, out=buf)
        assert res_out is buf and float(buf.item()) == 16.0
        res_sout = torch.ops.aten.add(a, 2.0, out=buf)
        assert res_sout is buf and float(buf.item()) == 17.0

        assert float(torch.ops.aten.pow(2.0, b).item()) == 111.0
        assert float(torch.ops.aten.pow(a, b).item()) == 222.0
        assert float(torch.ops.aten.pow(a, exponent=b).item()) == 222.0
        assert float(torch.ops.aten.pow(a, 2.0).item()) == 333.0
        assert float(torch.ops.aten.pow(a, exponent=2.0).item()) == 333.0

        def _div_out_mode(x, other, rounding_mode=None, out=None):
            out.copy_(torch.tensor([404.0], device="cpu"))
            return out
        lib.impl("div.out_mode", _div_out_mode, "CPU")
        lib.impl("sum.default", lambda x: torch.tensor([501.0], device="cpu"), "CPU")
        lib.impl("sum.dim_IntList", lambda x, dim, keepdim=False: torch.tensor([502.0], device="cpu"), "CPU")
        def _sum_intlist_out(x, dim, keepdim=False, out=None):
            out.copy_(torch.tensor([503.0], device="cpu"))
            return out
        lib.impl("sum.IntList_out", _sum_intlist_out, "CPU")
        lib.impl("any.default", lambda x: torch.tensor([True], device="cpu"), "CPU")
        lib.impl("any.dims", lambda x, dim, keepdim=False: torch.tensor([False], device="cpu"), "CPU")
        lib.impl("where.default", lambda cond: (torch.tensor([601.0], device="cpu"),), "CPU")
        lib.impl("where.self", lambda cond, x, y: torch.tensor([602.0], device="cpu"), "CPU")
        lib.impl("clamp.default", lambda x, min=None, max=None: torch.tensor([701.0], device="cpu"), "CPU")
        lib.impl("clamp.Tensor", lambda x, min=None, max=None: torch.tensor([702.0], device="cpu"), "CPU")

        assert float(torch.ops.aten.div(a, b).item()) == 401.0
        assert float(torch.ops.aten.div(a, b, rounding_mode=None).item()) == 402.0
        assert float(torch.ops.aten.div(a, b, rounding_mode="floor").item()) == 402.0
        assert float(torch.ops.aten.div(a, 2.0, rounding_mode=None).item()) == 403.0
        assert float(torch.ops.aten.div(a, 2.0, rounding_mode="trunc").item()) == 403.0
        res_dm = torch.ops.aten.div(a, b, rounding_mode=None, out=buf)
        assert res_dm is buf and float(buf.item()) == 404.0

        assert float(torch.ops.aten.sum(a).item()) == 501.0
        assert float(torch.ops.aten.sum(a, [0]).item()) == 502.0
        res_so = torch.ops.aten.sum(a, [0], out=buf)
        assert res_so is buf and float(buf.item()) == 503.0

        cond = torch.tensor([True], device="cpu")
        assert bool(torch.ops.aten.any(cond).item()) is True
        assert bool(torch.ops.aten.any(cond, [0]).item()) is False
        assert float(torch.ops.aten.where(cond)[0].item()) == 601.0
        assert float(torch.ops.aten.where(cond, a, b).item()) == 602.0
        assert float(torch.ops.aten.clamp(a, 0.0, 1.0).item()) == 701.0
        assert float(torch.ops.aten.clamp(a, b).item()) == 702.0
        assert float(torch.ops.aten.clamp(a, max=b).item()) == 702.0
    release_runtime_hooks("aten_packet_overload_routing")

    # P2-1: Positional-only proxy receiver allows keyword `self=` without collision
    assert float(torch.ops.aten.add(self=a, other=b).item()) == 9.0
    assert float(torch.ops.aten.add.Tensor(self=a, other=b).item()) == 9.0

    # P2-2: Special eager `.out` adapters validate and resize destination buffers like PyTorch
    x = torch.tensor([[1.0, 2.0]], device="cpu")
    w = torch.tensor([[3.0, 4.0]], device="cpu")
    bias = torch.tensor([3.0], device="cpu")
    for shape in ((1, 1), (0,), (3, 1)):
        dest = torch.full(shape, -1.0, device="cpu")
        ret = torch.ops.aten.linear.out(x, w, bias, out=dest)
        assert ret is dest
        assert tuple(dest.shape) == (1, 1)
        assert float(dest.item()) == 14.0


def test_aten_where_self_kwarg_and_named_outputs_unbiased_arange():
    """R7 P1: where(self=...) preserves condition position; named outputs, arange.start_out, and var/std unbiased bool route accurately."""
    cond = torch.tensor([False, True], device="cpu")
    x = torch.tensor([True, False], device="cpu")
    y = torch.tensor([True, True], device="cpu")
    assert torch.ops.aten.where(cond, x, y).tolist() == [True, False]
    assert torch.ops.aten.where(cond, self=x, other=y).tolist() == [True, False]
    assert torch.ops.aten.where(condition=cond, self=x, other=y).tolist() == [True, False]
    assert torch.ops.aten.where.self(cond, self=x, other=y).tolist() == [True, False]
    assert torch.ops.aten.where.self(condition=cond, self=x, other=y).tolist() == [True, False]
    out_w = torch.empty((0,), dtype=torch.bool, device="cpu")
    ret_w = torch.ops.aten.where(cond, self=x, other=y, out=out_w)
    assert ret_w is out_w and out_w.tolist() == [True, False]

    # Eager named output pair writeback for sort.values / topk.values / max.dim_max / min.dim_min
    vec = torch.tensor([3.0, 1.0, 2.0], device="cpu")
    sv, si = torch.empty((0,), device="cpu"), torch.empty((0,), dtype=torch.int64, device="cpu")
    rv, ri = torch.ops.aten.sort(vec, values=sv, indices=si)
    assert rv is sv and ri is si and sv.tolist() == [1.0, 2.0, 3.0] and si.tolist() == [1, 2, 0]
    tv, ti = torch.empty((0,), device="cpu"), torch.empty((0,), dtype=torch.int64, device="cpu")
    rv, ri = torch.ops.aten.topk(vec, 2, values=tv, indices=ti)
    assert rv is tv and ri is ti and tv.tolist() == [3.0, 2.0] and ti.tolist() == [0, 2]
    mv, mi = torch.empty((0,), device="cpu"), torch.empty((0,), dtype=torch.int64, device="cpu")
    rv, ri = torch.ops.aten.max(vec, 0, max=mv, max_values=mi)
    assert rv is mv and ri is mi and float(mv.item()) == 3.0 and int(mi.item()) == 0
    nv, ni = torch.empty((0,), device="cpu"), torch.empty((0,), dtype=torch.int64, device="cpu")
    rv, ri = torch.ops.aten.min(vec, 0, min=nv, min_indices=ni)
    assert rv is nv and ri is ni and float(nv.item()) == 1.0 and int(ni.item()) == 1

    # Distinct registered-kernel packet routing checks
    with runtime_hook("aten_r7_packet_routing"):
        lib = torch.library.Library("aten", "IMPL")
        lib.impl("sort.default", lambda t, dim=-1, descending=False: (torch.tensor([801.0]), torch.tensor([0])), "CPU")
        lib.impl("sort.stable", lambda t, stable=None, dim=-1, descending=False: (torch.tensor([802.0]), torch.tensor([0])), "CPU")
        lib.impl("sort.values", lambda t, dim=-1, descending=False, values=None, indices=None: (torch.tensor([803.0]), torch.tensor([0])), "CPU")
        lib.impl("sort.values_stable", lambda t, stable=None, dim=-1, descending=False, values=None, indices=None: (torch.tensor([804.0]), torch.tensor([0])), "CPU")
        lib.impl("topk.default", lambda t, k, dim=-1, largest=True, sorted=True: (torch.tensor([811.0]), torch.tensor([0])), "CPU")
        lib.impl("topk.values", lambda t, k, dim=-1, largest=True, sorted=True, values=None, indices=None: (torch.tensor([812.0]), torch.tensor([0])), "CPU")
        lib.impl("max.dim", lambda t, dim, keepdim=False: (torch.tensor([821.0]), torch.tensor([0])), "CPU")
        lib.impl("max.dim_max", lambda t, dim, keepdim=False, max=None, max_values=None: (torch.tensor([822.0]), torch.tensor([0])), "CPU")
        lib.impl("min.dim", lambda t, dim, keepdim=False: (torch.tensor([831.0]), torch.tensor([0])), "CPU")
        lib.impl("min.dim_min", lambda t, dim, keepdim=False, min=None, min_indices=None: (torch.tensor([832.0]), torch.tensor([0])), "CPU")
        lib.impl("arange.start_step", lambda s, e, step=1, **kw: torch.tensor([841.0]), "CPU")
        lib.impl("arange.start_out", lambda s, e, step=1, out=None: torch.tensor([842.0]), "CPU")
        lib.impl("var.default", lambda t, unbiased=True: torch.tensor([851.0]), "CPU")
        lib.impl("var.dim", lambda t, dim, unbiased=True, keepdim=False: torch.tensor([852.0]), "CPU")
        lib.impl("std.default", lambda t, unbiased=True: torch.tensor([861.0]), "CPU")
        lib.impl("std.dim", lambda t, dim, unbiased=True, keepdim=False: torch.tensor([862.0]), "CPU")

        assert float(torch.ops.aten.sort(vec)[0].item()) == 801.0
        assert float(torch.ops.aten.sort(vec, stable=True)[0].item()) == 802.0
        assert float(torch.ops.aten.sort(vec, values=sv, indices=si)[0].item()) == 803.0
        assert float(torch.ops.aten.sort(vec, stable=True, values=sv, indices=si)[0].item()) == 804.0
        assert float(torch.ops.aten.topk(vec, 2)[0].item()) == 811.0
        assert float(torch.ops.aten.topk(vec, 2, values=tv, indices=ti)[0].item()) == 812.0
        assert float(torch.ops.aten.max(vec, 0)[0].item()) == 821.0
        assert float(torch.ops.aten.max(vec, 0, max=mv, max_values=mi)[0].item()) == 822.0
        assert float(torch.ops.aten.min(vec, 0)[0].item()) == 831.0
        assert float(torch.ops.aten.min(vec, 0, min=nv, min_indices=ni)[0].item()) == 832.0
        assert float(torch.ops.aten.arange(0, 4, 2, device="cpu").item()) == 841.0
        assert float(torch.ops.aten.arange(0, 4, 2, out=sv).item()) == 842.0
        assert float(torch.ops.aten.var(vec, False).item()) == 851.0
        assert float(torch.ops.aten.var(vec, [0]).item()) == 852.0
        assert float(torch.ops.aten.std(vec, True).item()) == 861.0
        assert float(torch.ops.aten.std(vec, [0]).item()) == 862.0
    release_runtime_hooks("aten_r7_packet_routing")

    # R8 P1: Named output pairs reject invalid index/value dtypes or missing buffers with zero partial mutation
    big = torch.arange(257, dtype=torch.float32, device="cpu")
    for bad_dtype in (torch.uint8, torch.int32, torch.float32, torch.bool):
        val_buf = torch.tensor(-1.0, dtype=torch.float32, device="cpu")
        idx_buf = torch.tensor(1, dtype=bad_dtype, device="cpu")
        with pytest.raises(RuntimeError):
            torch.ops.aten.max(big, 0, max=val_buf, max_values=idx_buf)
        assert float(val_buf.item()) == -1.0
        assert bool(idx_buf.item()) is True if bad_dtype is torch.bool else float(idx_buf.item()) == 1.0

        val_s = torch.tensor([-1.0, -2.0, -3.0], dtype=torch.float32, device="cpu")
        idx_s = torch.tensor([1, 1, 1], dtype=bad_dtype, device="cpu")
        with pytest.raises(RuntimeError):
            torch.ops.aten.sort(vec, values=val_s, indices=idx_s)
        assert val_s.tolist() == [-1.0, -2.0, -3.0]
        with pytest.raises(RuntimeError):
            torch.ops.aten.topk(vec, 2, values=val_s, indices=idx_s)
        assert val_s.tolist() == [-1.0, -2.0, -3.0]
        with pytest.raises(RuntimeError):
            torch.ops.aten.min(vec, 0, min=val_buf, min_indices=idx_buf)
        assert float(val_buf.item()) == -1.0

    # Missing second destination buffer raises TypeError with zero mutation
    val_only = torch.tensor(-1.0, dtype=torch.float32, device="cpu")
    with pytest.raises(TypeError):
        torch.ops.aten.max(big, 0, max=val_only)
    assert float(val_only.item()) == -1.0

    # R8 P2: where.self_out rejects incompatible destination dtype with zero mutation
    bad_where_out = torch.tensor([-1.0, -1.0], dtype=torch.float32, device="cpu")
    with pytest.raises(RuntimeError):
        torch.ops.aten.where(cond, self=x, other=y, out=bad_where_out)
    assert bad_where_out.tolist() == [-1.0, -1.0]
