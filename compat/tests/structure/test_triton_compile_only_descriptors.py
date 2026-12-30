"""Tests for compile-only Triton warmup descriptors and launch_pdl option handling."""
import gc
import sys
import types
import weakref
from unittest import mock

import pytest


class _FakeWarmupDescriptor:
    """Mimics a compile-only pointer descriptor with data_ptr/dtype/shape."""

    def __init__(self, shape=(4,), dtype="float16"):
        self.shape = shape
        self.dtype = dtype

    def data_ptr(self):
        return 0


class _MarkerDescriptor:
    __jittor_triton_compile_only__ = True

    def __init__(self):
        self.shape = (8,)
        self.dtype = "float32"

    def data_ptr(self):
        return 0


class _MarkerSubclassDisabled(_MarkerDescriptor):
    __jittor_triton_compile_only__ = False


def test_compile_only_descriptor_registration_protocol_and_gc():
    from jittor.compat import triton as jt_triton

    class _LocalDescriptor:
        def __init__(self):
            self.shape = (2,)
            self.dtype = "float32"

        def data_ptr(self):
            return 0

    desc = _LocalDescriptor()
    assert not jt_triton.is_compile_only_descriptor(desc)
    assert not jt_triton.is_compile_only_descriptor(_LocalDescriptor)

    assert jt_triton.register_compile_only_descriptor(_LocalDescriptor) is _LocalDescriptor
    try:
        assert jt_triton.is_compile_only_descriptor(desc)
        assert not jt_triton.is_compile_only_descriptor(_LocalDescriptor)
        assert not jt_triton._args_have_jittor_var((desc,), {})
        assert not jt_triton._args_have_jittor_var(((desc,),), {})
    finally:
        assert jt_triton.unregister_compile_only_descriptor(_LocalDescriptor) is True
        assert jt_triton.unregister_compile_only_descriptor(_LocalDescriptor) is False
    assert not jt_triton.is_compile_only_descriptor(desc)

    # Class-attribute protocol and subclass opt-out
    assert jt_triton.is_compile_only_descriptor(_MarkerDescriptor())
    assert not jt_triton.is_compile_only_descriptor(_MarkerSubclassDisabled())
    assert not jt_triton._args_have_jittor_var((_MarkerDescriptor(),), {})

    # Validation errors
    with pytest.raises(TypeError):
        jt_triton.register_compile_only_descriptor(desc)
    with pytest.raises(ValueError):
        jt_triton.register_compile_only_descriptor(object)
    with pytest.raises(ValueError):
        jt_triton.register_compile_only_descriptor(tuple)
    assert jt_triton.unregister_compile_only_descriptor("not-a-type") is False

    # Atomic ownership token protocol (including tuple subclasses & re-registration)
    class _OwnedDesc(tuple):
        pass

    cls_ret, tok1 = jt_triton.register_compile_only_descriptor(_OwnedDesc, return_token=True)
    assert cls_ret is _OwnedDesc and tok1 is not None
    assert jt_triton.is_compile_only_descriptor(_OwnedDesc()) is True
    # Duplicate registration returns None token (caller does not own existing entry)
    cls_ret2, tok_dup = jt_triton.register_compile_only_descriptor(_OwnedDesc, return_token=True)
    assert cls_ret2 is _OwnedDesc and tok_dup is None
    # token=None or wrong token never unregisters
    assert jt_triton.unregister_compile_only_descriptor(_OwnedDesc, token=None) is False
    assert jt_triton.unregister_compile_only_descriptor(_OwnedDesc, token=object()) is False
    assert jt_triton.is_compile_only_descriptor(_OwnedDesc()) is True
    # Re-registration by another owner invalidates tok1
    assert jt_triton.unregister_compile_only_descriptor(_OwnedDesc, token=tok1) is True
    _, tok2 = jt_triton.register_compile_only_descriptor(_OwnedDesc, return_token=True)
    assert tok2 is not None and tok2 is not tok1
    assert jt_triton.unregister_compile_only_descriptor(_OwnedDesc, token=tok1) is False
    assert jt_triton.is_compile_only_descriptor(_OwnedDesc()) is True
    assert jt_triton.unregister_compile_only_descriptor(_OwnedDesc, token=tok2) is True
    assert jt_triton.is_compile_only_descriptor(_OwnedDesc()) is False

    # Dynamic descriptor classes must not be pinned by the registry
    refs = []
    for i in range(16):
        cls = type("DynamicDescriptor%d" % i, (), {})
        jt_triton.register_compile_only_descriptor(cls)
        refs.append(weakref.ref(cls))
        del cls
    for _ in range(3):
        gc.collect()
    assert sum(1 for r in refs if r() is not None) == 0

    # KeyboardInterrupt on any line inside register/unregister keeps live dict,
    # snapshot, and lock strictly consistent.
    import threading

    class _IntDesc:
        pass

    for action in (
        jt_triton.register_compile_only_descriptor,
        jt_triton.unregister_compile_only_descriptor,
    ):
        for offset in range(1, 55):
            tln = action.__code__.co_firstlineno + offset
            jt_triton.unregister_compile_only_descriptor(_IntDesc)
            if action is jt_triton.unregister_compile_only_descriptor:
                jt_triton.register_compile_only_descriptor(_IntDesc)
            fired = [False]

            def _tr(frame, event, arg, _code=action.__code__, _tln=tln, _f=fired):
                if frame.f_code is _code and event == "line" and frame.f_lineno == _tln and not _f[0]:
                    _f[0] = True
                    raise KeyboardInterrupt("inject descriptor interrupt")
                return _tr

            try:
                sys.settrace(_tr)
                action(_IntDesc)
            except KeyboardInterrupt:
                pass
            finally:
                sys.settrace(None)
            ok = [False]

            def _probe():
                if jt_triton._COMPILE_ONLY_DESCRIPTOR_LOCK.acquire(timeout=1.0):
                    ok[0] = True
                    jt_triton._COMPILE_ONLY_DESCRIPTOR_LOCK.release()

            th = threading.Thread(target=_probe)
            th.start()
            th.join(2.0)
            assert ok[0] is True
            in_refs = id(_IntDesc) in jt_triton._COMPILE_ONLY_DESCRIPTOR_REFS
            assert jt_triton.is_compile_only_descriptor(_IntDesc()) is in_refs
    jt_triton.unregister_compile_only_descriptor(_IntDesc)


def test_bridge_run_routes_compile_only_warmup_and_rejects_mixed_vars():
    from jittor.compat import triton as jt_triton
    from jittor.compat.triton import backend

    class _FakeVar:
        def __init__(self):
            self.shape = (4,)
            self.dtype = "float32"

        def data_ptr(self):
            return 0x1000

    orig_calls = []
    backend_calls = []

    class _FakeJITFunction:
        def run(self, *args, grid=None, warmup=False, **kwargs):
            orig_calls.append((args, grid, warmup, kwargs))
            return "orig-compiled"

    fake_real = types.SimpleNamespace(
        runtime=types.SimpleNamespace(jit=types.SimpleNamespace(JITFunction=_FakeJITFunction))
    )
    fake_jt = types.ModuleType("jittor")
    fake_jt.Var = _FakeVar

    jt_triton.register_compile_only_descriptor(_FakeWarmupDescriptor)
    prev_active = jt_triton._bridge_active
    try:
        jt_triton._bridge_active = False
        with mock.patch.object(backend, "is_available", return_value=True), \
             mock.patch.object(backend, "run", side_effect=lambda *a, **k: backend_calls.append((a, k)) or "backend"), \
             mock.patch.object(backend, "make_do_bench", side_effect=RuntimeError("skip bench")), \
             mock.patch.dict(sys.modules, {"jittor": fake_jt}):
            assert jt_triton.activate_bridge(real=fake_real) is True

            # Cannot register Var itself, its bases, or its subclasses
            class _SubVar(_FakeVar):
                pass
            with pytest.raises(ValueError):
                jt_triton.register_compile_only_descriptor(_FakeVar)
            with pytest.raises(ValueError):
                jt_triton.register_compile_only_descriptor(_SubVar)

            # Even if a Var subclass sets the marker, it is never a compile-only descriptor
            class _MarkedVar(_FakeVar):
                __jittor_triton_compile_only__ = True
            assert not jt_triton.is_compile_only_descriptor(_MarkedVar())

            jf = _FakeJITFunction()
            desc = _FakeWarmupDescriptor()
            var = _FakeVar()

            # 1. Pure compile-only warmup delegates straight to upstream Triton
            res = jf.run(desc, 16, grid=(1,), warmup=True, num_warps=4)
            assert res == "orig-compiled"
            assert len(orig_calls) == 1 and orig_calls[0][2] is True
            assert len(backend_calls) == 0

            # 2. Nested tuple compile-only warmup delegates to upstream Triton
            res = jf.run((desc,), grid=(1,), warmup=True)
            assert res == "orig-compiled"
            assert len(orig_calls) == 2

            # 3. Mixing compile-only descriptor with real Jittor Var during warmup raises TypeError
            with pytest.raises(TypeError, match="cannot mix real Jittor tensors"):
                jf.run(desc, var, grid=(1,), warmup=True)
            with pytest.raises(TypeError, match="cannot mix real Jittor tensors"):
                jf.run((desc,), x=(var,), grid=(1,), warmup=True)

            # 4. Non-warmup launch mixing compile-only descriptor with real Jittor Var raises TypeError
            with pytest.raises(TypeError, match="requires warmup=True"):
                jf.run(desc, var, grid=(1,), warmup=False)

            # 5. Non-warmup pure descriptor call falls through to upstream (not claimed by Jittor)
            res = jf.run(desc, grid=(1,), warmup=False)
            assert res == "orig-compiled"
            assert len(orig_calls) == 3

            # 6. Normal real Jittor Var call still routes to backend
            res = jf.run(var, grid=(1,), warmup=False)
            assert res == "backend"
            assert len(backend_calls) == 1

            # 7. backend._is_tensor rejects compile-only descriptors even directly
            with mock.patch.object(backend, "_is_var", return_value=False):
                assert backend._is_tensor(desc) is False
                assert backend._is_tensor(_MarkerDescriptor()) is False

            # 8. Nested list/dict containers cannot bypass mixed-var or non-warmup guards
            with pytest.raises(TypeError, match="cannot mix real Jittor tensors"):
                jf.run(desc, [var], grid=(1,), warmup=True)
            with pytest.raises(TypeError, match="cannot mix real Jittor tensors"):
                jf.run(desc, {"v": var}, grid=(1,), warmup=True)
            with pytest.raises(TypeError, match="requires warmup=True"):
                jf.run([desc], var, grid=(1,), warmup=False)
            with pytest.raises(TypeError, match="requires warmup=True"):
                jf.run({"d": desc}, var, grid=(1,), warmup=False)

            # 9. Cyclic tuple subclasses and self-referential lists/dicts terminate safely
            class _CyclicTuple(tuple):
                def __iter__(self):
                    return iter((self,))

            cyclic_tup = _CyclicTuple((1, 2))
            assert jf.run(var, cyclic_tup, grid=(1,), warmup=True) == "backend"

            self_list = [desc]
            self_list.append(self_list)
            assert jf.run(self_list, grid=(1,), warmup=True) == "orig-compiled"
            self_dict = {"d": desc}
            self_dict["self"] = self_dict
            assert jf.run(self_dict, grid=(1,), warmup=True) == "orig-compiled"

            # 10. Class protocol requires strict `is True` (ignores truthy strings,
            # properties, and objects with raising __bool__)
            class _TruthyStringMarker:
                __jittor_triton_compile_only__ = "false"

            class _PropertyMarker:
                @property
                def __jittor_triton_compile_only__(self):
                    return False

            class _RaisingBool:
                def __bool__(self):
                    raise RuntimeError("must not call __bool__")

            class _RaisingMarker:
                __jittor_triton_compile_only__ = _RaisingBool()

            assert jt_triton.is_compile_only_descriptor(_TruthyStringMarker()) is False
            assert jt_triton.is_compile_only_descriptor(_PropertyMarker()) is False
            assert jt_triton.is_compile_only_descriptor(_RaisingMarker()) is False

            # 11. Builtin types (including memoryview, ellipsis, NotImplementedType)
            # and non-isinstance-usable typing forms like typing.Any cannot be registered
            import typing
            for builtin_cls in (
                int, float, str, list, dict, bool,
                memoryview, type(Ellipsis), type(NotImplemented), super, property,
            ):
                with pytest.raises(ValueError):
                    jt_triton.register_compile_only_descriptor(builtin_cls)
            with pytest.raises((TypeError, ValueError)):
                jt_triton.register_compile_only_descriptor(typing.Any)

            # 12. Wrapped descriptors/Vars in dict keys, sets, frozensets, and
            # tl.constexpr wrappers cannot bypass mixed-var or non-warmup guards
            constexpr = jt_triton.language.constexpr
            for a0, a1 in (
                (var, {desc: 0}),
                (var, {desc}),
                (var, frozenset((desc,))),
                (var, constexpr(desc)),
                (desc, constexpr(var)),
            ):
                with pytest.raises(TypeError, match="cannot mix real Jittor tensors"):
                    jf.run(a0, META=a1, grid=(1,), warmup=True)
                with pytest.raises(TypeError, match="requires warmup=True"):
                    jf.run(a0, META=a1, grid=(1,), warmup=False)

            # 13. Interleaved dynamic registration + query under GC churn must
            # never deadlock or raise dictionary-changed-size RuntimeError
            for _ in range(5000):
                dyn = type("_DynDesc", (), {})
                jt_triton.register_compile_only_descriptor(dyn)
                assert jt_triton.is_compile_only_descriptor(dyn()) is True
            gc.collect()

            # 14. Interrupting descriptor registration/unregistration/lookup releases
            # the lock immediately even while the caught exception traceback is kept alive
            import threading

            def _other_can_acquire_desc_lock():
                out = []

                def _w():
                    ok = jt_triton._COMPILE_ONLY_DESCRIPTOR_LOCK.acquire(timeout=0.5)
                    out.append(ok)
                    if ok:
                        jt_triton._COMPILE_ONLY_DESCRIPTOR_LOCK.release()

                t = threading.Thread(target=_w)
                t.start()
                t.join()
                return out[0]

            _probe_cls = type("_R6UnregProbe", (tuple,), {})
            _probe_desc, _probe_tok = jt_triton.register_compile_only_descriptor(
                _probe_cls, return_token=True
            )
            assert _probe_desc is _probe_cls
            assert jt_triton.unregister_compile_only_descriptor(
                _probe_cls, token=_probe_tok
            ) is True

            for fn, make_call in (
                (
                    jt_triton.register_compile_only_descriptor,
                    lambda k: lambda: jt_triton.register_compile_only_descriptor(
                        type("_R6Reg_%s" % k, (tuple,), {}), return_token=True
                    ),
                ),
                (
                    jt_triton.unregister_compile_only_descriptor,
                    lambda k: (
                        lambda c: (
                            lambda tok: lambda: jt_triton.unregister_compile_only_descriptor(
                                c, token=tok
                            )
                        )(jt_triton.register_compile_only_descriptor(c, return_token=True)[1])
                    )(type("_R6Unreg_%s" % k, (tuple,), {})),
                ),
                (
                    jt_triton.is_compile_only_descriptor,
                    lambda k: (
                        lambda c: lambda: jt_triton.is_compile_only_descriptor(c())
                    )(type("_R6Is_%s" % k, (tuple,), {})),
                ),
            ):
                evs = []
                counts = {}

                def _rec(frame, event, arg, _fn=fn):
                    if frame.f_code is _fn.__code__ and event == "line":
                        ln = frame.f_lineno
                        counts[ln] = counts.get(ln, 0) + 1
                        evs.append((ln, counts[ln]))
                    return _rec

                sys.settrace(_rec)
                try:
                    make_call("probe")()
                finally:
                    sys.settrace(None)
                assert evs
                for ln, occ in evs:
                    saved = []
                    rem = [occ]

                    def _arm(frame, event, arg, _fn=fn, _ln=ln, _rem=rem):
                        if frame.f_code is _fn.__code__ and event == "line" and frame.f_lineno == _ln:
                            _rem[0] -= 1
                            if _rem[0] == 0:
                                raise KeyboardInterrupt("r6 desc inject")
                        return _arm

                    call = make_call("%d_%d" % (ln, occ))
                    sys.settrace(_arm)
                    try:
                        call()
                    except KeyboardInterrupt as exc:
                        saved.append(exc)
                    finally:
                        sys.settrace(None)
                    assert _other_can_acquire_desc_lock()
                    saved.clear()

            # 15. Interrupting _evict_compile_only_descriptor never leaves dead weakref in snapshot
            ev_probe = type("_R7EvictProbe", (tuple,), {})
            jt_triton.register_compile_only_descriptor(ev_probe)
            ev_cid = id(ev_probe)
            ev_ref = jt_triton._COMPILE_ONLY_DESCRIPTOR_REFS[ev_cid][0]
            ev_lines = []
            ev_counts = {}

            def _rec_ev(frame, event, arg):
                if frame.f_code is jt_triton._evict_compile_only_descriptor.__code__ and event == "line":
                    ln = frame.f_lineno
                    ev_counts[ln] = ev_counts.get(ln, 0) + 1
                    ev_lines.append((ln, ev_counts[ln]))
                return _rec_ev

            sys.settrace(_rec_ev)
            try:
                jt_triton._evict_compile_only_descriptor(ev_ref, ev_cid)
            finally:
                sys.settrace(None)
            del ev_probe
            assert ev_lines
            for ln, occ in ev_lines:
                ev_cls = type("_R7Evict_%d_%d" % (ln, occ), (tuple,), {})
                jt_triton.register_compile_only_descriptor(ev_cls)
                cid = id(ev_cls)
                ref = jt_triton._COMPILE_ONLY_DESCRIPTOR_REFS[cid][0]
                rem = [occ]

                def _arm_ev(frame, event, arg, _ln=ln, _rem=rem):
                    if (frame.f_code is jt_triton._evict_compile_only_descriptor.__code__
                            and event == "line" and frame.f_lineno == _ln):
                        _rem[0] -= 1
                        if _rem[0] == 0:
                            raise KeyboardInterrupt("r7 evict inject")
                    return _arm_ev

                sys.settrace(_arm_ev)
                try:
                    jt_triton._evict_compile_only_descriptor(ref, cid)
                except KeyboardInterrupt:
                    pass
                finally:
                    sys.settrace(None)
                assert _other_can_acquire_desc_lock()
                if cid not in jt_triton._COMPILE_ONLY_DESCRIPTOR_REFS:
                    assert ref not in jt_triton._COMPILE_ONLY_DESCRIPTOR_SNAPSHOT
                else:
                    jt_triton.unregister_compile_only_descriptor(ev_cls)
                del ev_cls
    finally:
        jt_triton._bridge_active = prev_active
        jt_triton.unregister_compile_only_descriptor(_FakeWarmupDescriptor)


def test_triton_call_split_options_launch_pdl():
    from jittor.kernels.triton import _split_options

    # launch_pdl=False as compiler option is accepted and omitted from compiler tuple
    vals, comp = _split_options(frozenset(("x", "y")), {"launch_pdl": False, "num_warps": 4})
    assert vals == {}
    assert comp == (("num_warps", 4),)

    # launch_pdl=True as compiler option raises NotImplementedError
    with pytest.raises(NotImplementedError, match="launch_pdl"):
        _split_options(frozenset(("x", "y")), {"launch_pdl": True})

    # Non-bool launch_pdl raises TypeError
    with pytest.raises(TypeError, match="launch_pdl"):
        _split_options(frozenset(("x", "y")), {"launch_pdl": 1})

    # When launch_pdl is a declared kernel parameter, it binds as a parameter value
    vals, comp = _split_options(
        frozenset(("x", "launch_pdl")),
        {"launch_pdl": False, "num_stages": 2},
    )
    assert vals == {"launch_pdl": False}
    assert comp == (("num_stages", 2),)
