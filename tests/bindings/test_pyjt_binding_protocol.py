# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# Maintainers: Dun Liang <randonlang@gmail.com>.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""CPython-protocol conformance of the generated pyjt bindings.

These are not tests of any operator: they cover the contract between the
generated ``jittor_core`` types and CPython itself -- object lifetime, the
``tp_new``/``tp_init``/``tp_dealloc`` sequence, argument conversion errors.
A break here shows up as a crash or as silently wrong data, never as a normal
Python exception, which is why each case is spelled out separately.
"""

import gc
import signal
import sys
import textwrap
import unittest
import weakref

import jittor as jt
import jittor_core
import numpy as np

from _helpers.child_process import run_python_child
from _helpers.assertions import expect_error


def run_in_subprocess(body):
    """Run ``body`` in a fresh interpreter and return the CompletedProcess.

    Used for cases whose pre-fix behaviour is a segfault: a crash inside the
    test process would take the whole session down with it, so the assertion
    has to be made on a child process' return code.

    ``crash_isolated`` is what makes that true. Jittor's process-level SIGCHLD
    handler quick-exits the parent when a direct child dies from a signal, so
    without the shell in between a regressed case here would not fail -- it
    would make pytest disappear mid-run with no output (6.C31).
    """
    source = "import jittor as jt\nimport jittor_core\n" + textwrap.dedent(body)
    return run_python_child(["-c", source], text=False, merge_stderr=True,
                            timeout=1800, crash_isolated=True)


class TestConstructionFailureDealloc(unittest.TestCase):
    """A failed ``tp_init`` must not leave a C++ destructor to run on zeros."""

    def test_ring_buffer_no_args_raises_instead_of_crashing(self):
        # ``PyType_GenericNew`` zeroes the instance, then ``tp_init`` finds no
        # matching overload and returns -1, and CPython goes straight to
        # ``tp_dealloc``.  Without a "constructed" flag the generated dealloc
        # runs ``~PyMultiprocessRingBuffer()`` on that zeroed storage, which
        # dereferences a null ``rb`` -> segfault.
        proc = run_in_subprocess(
            """
            try:
                jittor_core.RingBuffer()
            except Exception:
                print("RAISED")
            else:
                print("NO_ERROR")
            print("SURVIVED")
            """
        )
        output = proc.stdout.decode("utf8", "replace")
        self.assertEqual(proc.returncode, 0, output)
        self.assertIn("SURVIVED", output)
        self.assertIn("RAISED", output)

    def test_ring_buffer_bad_argument_types_raise_instead_of_crashing(self):
        proc = run_in_subprocess(
            """
            for args in [("not an int",), (1, 2, 3, 4)]:
                try:
                    jittor_core.RingBuffer(*args)
                except Exception:
                    pass
            print("SURVIVED")
            """
        )
        output = proc.stdout.decode("utf8", "replace")
        self.assertEqual(proc.returncode, 0, output)
        self.assertIn("SURVIVED", output)

    def test_ring_buffer_still_works_when_constructed(self):
        # The guard must not break the normal path.
        rb = jittor_core.RingBuffer(1024)
        rb.push(42)
        assert rb.pop() == 42
        del rb

    def test_var_lifetime_unaffected(self):
        # VarHolder carries the same flag word; ordinary create/destroy must
        # still work and still free.
        for _ in range(100):
            v = jt.array([1.0, 2.0])
            v.foo = 1
            assert v.foo == 1
            del v


class TestSliceUnpack(unittest.TestCase):
    """``PySlice_Unpack`` failures must not become slice bounds.

    CPython returns -1 and leaves ``start``/``stop``/``step`` untouched when a
    slice is unusable (``step == 0``, or an ``__index__`` that raises), so the
    converter has to check the return value before reading them -- otherwise
    uninitialised stack is what reaches getitem/setitem.
    """

    def setUp(self):
        self.a = jt.array(np.arange(20, dtype="float32").reshape(4, 5))

    def test_zero_step_getitem_raises_value_error(self):
        for index in (
            lambda a: a[::0],
            lambda a: a[1:3:0],
            lambda a: a[0, ::0],
            lambda a: a[::0, 0],
            lambda a: a[::0, ::0],
        ):
            with self.assertRaises(ValueError):
                index(self.a)

    def test_zero_step_setitem_raises_value_error(self):
        b = jt.array(np.arange(20, dtype="float32").reshape(4, 5))
        with self.assertRaises(ValueError):
            b[::0] = 1.0
        # the failed store must not have touched the data
        np.testing.assert_array_equal(
            b.numpy(), np.arange(20, dtype="float32").reshape(4, 5))

    def test_failing_index_protocol_propagates(self):
        class Boom:
            def __index__(self):
                raise RuntimeError("boom")

        with self.assertRaises(Exception) as ctx:
            self.a[:: Boom()]
        self.assertNotIsInstance(ctx.exception, SystemError)

    def test_normal_slices_still_work(self):
        np_a = np.arange(20, dtype="float32").reshape(4, 5)
        np.testing.assert_array_equal(self.a[::2].numpy(), np_a[::2])
        np.testing.assert_array_equal(self.a[::-1].numpy(), np_a[::-1])
        np.testing.assert_array_equal(self.a[1:3, ::2].numpy(), np_a[1:3, ::2])


class TestInstanceDictParticipatesInGC(unittest.TestCase):
    """A type with an instance ``__dict__`` must be collectable.

    ``tp_dictoffset`` was set without ``Py_TPFLAGS_HAVE_GC``/traverse/clear, so
    any cycle closed through the dict -- ``v.foo = v``, or the ``grad``/``_base``
    back-pointers a torch shim hangs off a tensor -- was never collected, and
    each leaked wrapper pinned its whole graph and the device memory behind it.
    """

    def test_var_type_is_gc_enabled(self):
        Py_TPFLAGS_HAVE_GC = 1 << 14
        self.assertTrue(jt.Var.__flags__ & Py_TPFLAGS_HAVE_GC)
        self.assertTrue(gc.is_tracked(jt.array([1.0])))

    def test_self_referencing_var_is_collected(self):
        gc.collect()
        jt.gc()
        before = jt.introspection.counters.live_vars
        for _ in range(50):
            v = jt.array([1.0, 2.0])
            v.self_ref = v          # cycle through the instance dict
            del v
        gc.collect()
        jt.gc()
        after = jt.introspection.counters.live_vars
        self.assertEqual(after, before)

    def test_two_var_cycle_is_collected(self):
        gc.collect()
        jt.gc()
        before = jt.introspection.counters.live_vars
        for _ in range(20):
            a = jt.array([1.0])
            b = jt.array([2.0])
            a.peer = b
            b.peer = a
            del a, b
        gc.collect()
        jt.gc()
        self.assertEqual(jt.introspection.counters.live_vars, before)

    def test_attributes_and_dict_still_work(self):
        v = jt.array([1.0])
        v.foo = 42
        self.assertEqual(v.foo, 42)
        self.assertEqual(v.__dict__["foo"], 42)
        self.assertEqual(vars(v)["foo"], 42)
        del v.foo
        self.assertFalse(hasattr(v, "foo"))

    def test_native_var_weakrefs_expire_once_with_and_without_cycles(self):
        for cyclic in (False, True):
            released = []
            value = jt.array([1.0])
            self.assertIs(type(value), jt.Var)
            if cyclic:
                value.peer = value
            reference = weakref.ref(value)
            finalizer = weakref.finalize(value, released.append, "done")
            self.assertIs(reference(), value)
            del value
            if cyclic:
                gc.collect()
            self.assertIsNone(reference())
            self.assertFalse(finalizer.alive)
            gc.collect()
            self.assertEqual(released, ["done"])

    def test_var_weakref_finalizer_cannot_resurrect_dying_view_base(self):
        # Native non-owning views and cyclic references must see None from both
        # _view_base_object() and _storage_view_base_object() inside weakref
        # finalizers instead of resurrecting a VarHolder mid-tp_dealloc.
        for cyclic in (False, True):
            observed = []
            base = jt.array([1.0, 2.0, 3.0, 4.0]).sync()
            view = base[1:3]
            self.assertIs(view._view_base_object(), base)
            self.assertIs(view._storage_view_base_object(), base)
            if cyclic:
                base.self_ref = base

            def inspect_view(target=view, out=observed):
                out.append((
                    target._view_base_object(),
                    target._storage_view_base_object(),
                ))

            base_ref = weakref.ref(base)
            fin = weakref.finalize(base, inspect_view)
            del base
            if cyclic:
                gc.collect()
            self.assertFalse(fin.alive)
            self.assertIsNone(base_ref())
            self.assertEqual(observed, [(None, None)])
            self.assertIsNone(view._view_base_object())
            self.assertIsNone(view._storage_view_base_object())
            np.testing.assert_allclose(view.numpy(), [2.0, 3.0])

        # Also verify views constructed via _transpose_view_source and _strided_view
        # cannot resurrect a cyclic base inside a weakref finalizer.
        t_base = jt.array(np.arange(6, dtype=np.float32).reshape(2, 3)).sync()
        t_base.self_ref = t_base
        t_view = t_base.transpose(1, 0)
        t_src = t_view._transpose_view_source()
        s_view = t_view._strided_view((2, 3), (3, 1), 0)
        self.assertIs(t_src._view_base_object(), t_base)
        self.assertIs(s_view._view_base_object(), t_base)
        t_obs = []
        t_ref = weakref.ref(t_base)

        def inspect_extra(v1=t_src, v2=s_view, out=t_obs):
            out.append((
                v1._view_base_object(), v1._storage_view_base_object(),
                v2._view_base_object(), v2._storage_view_base_object(),
            ))

        t_fin = weakref.finalize(t_base, inspect_extra)
        del t_view, t_base
        gc.collect()
        self.assertFalse(t_fin.alive)
        self.assertIsNone(t_ref())
        self.assertEqual(t_obs, [(None, None, None, None)])

        # Torch-style owning view subclass broken by cyclic GC must likewise
        # observe None without resurrecting the dying base.
        class OwningTensor(jt.Var):
            __slots__ = ()
            _frontend_view_base_ownership = True

        observed_owning = []
        token = jittor_core._set_tensor_frontend_type(OwningTensor)
        try:
            base = jt.array([10.0, 20.0, 30.0]).sync()
            view = base[1:]
            self.assertIs(type(base), OwningTensor)
            self.assertIs(type(view), OwningTensor)
            self.assertIs(view._view_base_object(), base)
            self.assertIs(view._storage_view_base_object(), base)
            base.cycle_view = view
            view_ref = weakref.ref(view)
            base_ref = weakref.ref(base)

            callback_calls = []

            def inspect_owning(vref=view_ref, out=observed_owning, calls=callback_calls):
                v = vref()
                calls.append(v is not None)
                if v is not None:
                    out.append((v._view_base_object(), v._storage_view_base_object()))

            fin = weakref.finalize(base, inspect_owning)
            del base, view
            gc.collect()
            self.assertFalse(fin.alive)
            self.assertEqual(len(callback_calls), 1)
            self.assertIsNone(base_ref())
            self.assertIsNone(view_ref())
            for pair in observed_owning:
                self.assertEqual(pair, (None, None))

            # Real view reanchoring (_reanchor_views_to_flat) over a shared flat
            # alias updates both base_weakref and retained base_owner_weakref to
            # the new flat root; a subsequent detached rebind (_rebind_detached)
            # orphans writeback while keeping retained base_owner alive until
            # the cycle is collected.
            orig = jt.array([1.0, 2.0, 3.0]).sync()
            owning_view = orig[1:]
            self.assertIs(owning_view._view_base_object(), orig)
            self.assertIs(owning_view._storage_view_base_object(), orig)
            flat = orig._storage_flat_view()
            self.assertTrue(orig._reanchor_views_to_flat(flat))
            self.assertIs(owning_view._view_base_object(), flat)
            self.assertIs(owning_view._storage_view_base_object(), flat)
            # Orphan writeback via detached rebind on flat; base_owner still
            # retains flat cleanly, and collecting a flat<->owning_view cycle
            # clears both weakrefs before finalizers run.
            flat._rebind_detached(jt.array([9.0, 8.0, 7.0, 6.0]).sync())
            self.assertIs(owning_view._view_base_object(), flat)
            self.assertIsNone(owning_view._storage_view_base_object())
            flat.cycle_view = owning_view
            flat_ref = weakref.ref(flat)
            owning_view_ref = weakref.ref(owning_view)
            reanchor_obs = []
            reanchor_fin = weakref.finalize(
                flat,
                lambda vref=owning_view_ref, out=reanchor_obs: (
                    out.append((vref()._view_base_object(), vref()._storage_view_base_object()))
                    if vref() is not None else out.append(("expired", "expired"))
                ),
            )
            del orig, flat, owning_view
            gc.collect()
            self.assertFalse(reanchor_fin.alive)
            self.assertIsNone(flat_ref())
            self.assertIsNone(owning_view_ref())
            self.assertIn(reanchor_obs, ([(None, None)], [("expired", "expired")]))

            # Non-owning plain jt.Var view over a cyclic OwningTensor base must
            # observe (None, None) deterministically when the base is collected.
            orig2 = jt.array([4.0, 5.0, 6.0]).sync()
            orig2.self_ref = orig2
            plain_token = jittor_core._set_tensor_frontend_type(jt.Var)
            try:
                plain_view = orig2[1:]
            finally:
                jittor_core._reset_tensor_frontend_type(plain_token)
            orig2_obs = []
            orig2_ref = weakref.ref(orig2)
            fin2 = weakref.finalize(
                orig2,
                lambda v=plain_view, out=orig2_obs: out.append(
                    (v._view_base_object(), v._storage_view_base_object())
                ),
            )
            del orig2
            gc.collect()
            self.assertFalse(fin2.alive)
            self.assertIsNone(orig2_ref())
            self.assertEqual(orig2_obs, [(None, None)])
            del plain_view
        finally:
            jittor_core._reset_tensor_frontend_type(token)

        # Dying view must unlink from parent->views before weakref finalizers run,
        # so a callback mutating the parent never walks into the dying view.
        parent = jt.array([1.0, 2.0, 3.0]).sync()
        child = parent[1:]
        mutated = []

        def mutate_parent(p=parent, flag=mutated):
            p.assign(jt.array([9.0, 8.0, 7.0]).sync())
            flag.append(True)

        child_fin = weakref.finalize(child, mutate_parent)
        del child
        self.assertFalse(child_fin.alive)
        self.assertEqual(mutated, [True])
        np.testing.assert_allclose(parent.numpy(), [9.0, 8.0, 7.0])

        # Weakref callback invoking _state_capture_end() while a rebound tensor
        # is dying (both direct refcount-0 and cyclic GC) must not recover it.
        for cyclic in (False, True):
            captured = []
            state_var = jt.array([1.0, 2.0]).sync()
            if cyclic:
                state_var.self_ref = state_var
            jittor_core._state_capture_begin()
            try:
                state_var.assign(jt.array([3.0, 4.0]).sync())
                state_ref = weakref.ref(state_var)
                state_fin = weakref.finalize(
                    state_var, lambda out=captured: out.append(jittor_core._state_capture_end())
                )
                del state_var
                if cyclic:
                    gc.collect()
                self.assertFalse(state_fin.alive)
                self.assertIsNone(state_ref())
                self.assertEqual(captured, [[]])
            finally:
                if not captured:
                    jittor_core._state_capture_end()

        # Multi-holder state capture where one captured holder is cyclic-GC'd
        # during _state_capture_end() (while another remains live) must skip
        # the expired entry safely and return only the live holder.
        live_var = jt.array([1.0, 2.0]).sync()
        dead_var = jt.array([5.0, 6.0]).sync()
        dead_var.self_ref = dead_var
        dead_ref = weakref.ref(dead_var)
        multi_captured = []
        jittor_core._state_capture_begin()
        try:
            live_var.assign(jt.array([3.0, 4.0]).sync())
            dead_var.assign(jt.array([7.0, 8.0]).sync())
            multi_fin = weakref.finalize(
                dead_var, lambda out=multi_captured: out.append(jittor_core._state_capture_end())
            )
            del dead_var
            gc.collect()
            self.assertFalse(multi_fin.alive)
            self.assertIsNone(dead_ref())
            self.assertEqual(len(multi_captured), 1)
            self.assertEqual(len(multi_captured[0]), 1)
            self.assertIs(multi_captured[0][0][0], live_var)
        finally:
            if not multi_captured:
                jittor_core._state_capture_end()

        # Failed tp_init must still clear weakrefs safely without running ~VarHolder.
        uninit = jt.Var.__new__(jt.Var)
        uninit_ref = weakref.ref(uninit)
        uninit_done = []
        weakref.finalize(uninit, uninit_done.append, "cleared")
        del uninit
        gc.collect()
        self.assertIsNone(uninit_ref())
        self.assertEqual(uninit_done, ["cleared"])

    def test_var_subtype_converts_and_releases_its_type_and_slots(self):
        class Tensor(jt.Var):
            __slots__ = ("peer",)

        self.assertGreater(jt.Var.__weakrefoffset__, 0)
        self.assertEqual(Tensor.__weakrefoffset__, jt.Var.__weakrefoffset__)

        type_ref = weakref.ref(Tensor)
        value = Tensor([1.0, 2.0])
        value_ref = weakref.ref(value)
        np.testing.assert_allclose(
            jittor_core.ops.add(value, value).numpy(), [2.0, 4.0])
        with self.assertRaises((TypeError, RuntimeError)):
            Tensor(object())
        value.peer = value
        Tensor.instance = value
        del value, Tensor
        gc.collect()
        jt.gc()
        self.assertIsNone(value_ref())
        self.assertIsNone(type_ref())

    def test_frontend_result_type_and_scoped_factory_restore(self):
        class Tensor(jt.Var):
            pass

        value = Tensor([1.0, 2.0])
        for result in (value + 1, value.reshape((2, 1)),
                       jittor_core.ops.add(value, value)):
            self.assertIs(type(result), Tensor)
        token = jittor_core._set_tensor_frontend_type(Tensor)
        try:
            self.assertIs(type(jt.array([3.0])), Tensor)
            nested = jittor_core._set_tensor_frontend_type(jt.Var)
            try:
                self.assertIs(type(jt.array([4.0])), jt.Var)
            finally:
                jittor_core._reset_tensor_frontend_type(nested)
            self.assertIs(type(jt.array([5.0])), Tensor)
        finally:
            jittor_core._reset_tensor_frontend_type(token)
        self.assertIs(type(jt.array([6.0])), jt.Var)
        with self.assertRaises((TypeError, RuntimeError)):
            jittor_core._set_tensor_frontend_type(object)

    def test_frontend_backward_callback_keeps_creation_type(self):
        class Tensor(jt.Var):
            pass

        observed = []

        class Double(jt.Function):
            def execute(self, value):
                return value * 2

            def grad(self, output_grad):
                observed.append(type(output_grad))
                return output_grad * 2

        token = jittor_core._set_tensor_frontend_type(Tensor)
        try:
            value = jt.array([1.0, 2.0])
        finally:
            jittor_core._reset_tensor_frontend_type(token)
        # tape_together receives vectors of tensors, outside a factory scope.
        result = Double()(value)
        gradient = jt.grad(result.sum(), value)
        np.testing.assert_allclose(gradient.numpy(), [2.0, 2.0])
        self.assertEqual(observed, [Tensor])
        self.assertIs(type(jt.array([0.0])), jt.Var)

    def test_state_capture_end_preserves_owner_refcount(self):
        x = jt.array([1.0, 2.0, 3.0]).sync()
        gc.collect()
        before_rc = sys.getrefcount(x)
        for step in range(5):
            jittor_core._state_capture_begin()
            x.assign(jt.array([float(step + 2), float(step + 3), float(step + 4)]).sync())
            records = jittor_core._state_capture_end()
            self.assertEqual(len(records), 1)
            self.assertIs(records[0][0], x)
            del records
            gc.collect()
            self.assertEqual(sys.getrefcount(x), before_rc)
        np.testing.assert_allclose(x.numpy(), np.array([6.0, 7.0, 8.0], dtype=np.float32))

class TestScalarConversionBuffer(unittest.TestCase):
    """A converted Python scalar must survive until its consumer copies it.

    Scalar -> 1-element-array conversion used to hand back the address of one
    process-wide union, so whatever ran between the conversion and the copy
    could overwrite the value.  ``Var.data = 2.0`` is exactly that shape: the
    binding converts 2.0, then ``set_data`` syncs the graph, and a python
    callback executing inside that sync (numpy_code, fetch) converts scalars of
    its own.
    """

    @jt.flag_scope(use_cuda=0)
    def test_set_data_scalar_survives_callback_during_sync(self):
        def fwd(np_out, data):
            # runs during the sync that set_data performs
            jt.array(7.0)
            data["outputs"][0][:] = 1.0

        x = jt.numpy_code([(1,)], ["float32"], [jt.zeros(1)], fwd)[0]
        b = x + 0.0
        b.data = 2.0
        np.testing.assert_allclose(b.numpy(), [2.0])

    def test_scalar_arrays_are_correct(self):
        np.testing.assert_allclose(jt.array(1.5).numpy(), 1.5)
        np.testing.assert_array_equal(jt.array(7).numpy(), 7)
        np.testing.assert_array_equal(jt.array(True).numpy(), True)
        self.assertEqual(str(jt.array(1.5).dtype), "float32")
        self.assertEqual(str(jt.array(7).dtype), "int32")
        self.assertEqual(str(jt.array(True).dtype), "bool")

class TestKeywordArguments(unittest.TestCase):
    """Keyword arguments must be mapped to parameter slots before type checks.

    Three failures came out of doing it the other way round: a signature with
    no keyword-fillable parameter never looked at ``kw`` at all and dropped
    whatever was passed; overload selection probed ``args[tid]``, which under
    FASTCALL holds a *keyword value* once ``tid >= n``, so the answer depended
    on the order the caller wrote its keywords; and the single
    ``PyErr_Occurred()`` check ran before the keyword conversions, so an
    overflowing keyword value was used anyway.
    """

    def setUp(self):
        self.x = jt.array(np.arange(12, dtype="float32").reshape(3, 4))

    def test_unknown_keyword_is_rejected(self):
        # detach() takes no keyword-fillable parameter at all; the keyword used
        # to be dropped and the call to succeed with default semantics.
        with self.assertRaises(Exception):
            self.x.detach(non_blocking=True)

    def test_keyword_order_does_not_change_the_overload(self):
        a = self.x.sum(dim=1, keepdims=True)
        b = self.x.sum(keepdims=True, dim=1)
        self.assertEqual(a.shape, b.shape)
        np.testing.assert_allclose(a.numpy(), b.numpy())
        np.testing.assert_allclose(
            a.numpy(), self.x.numpy().sum(axis=1, keepdims=True))

    def test_overflowing_keyword_value_raises(self):
        # PyLong_AsLong overflows, sets OverflowError and returns -1; the old
        # code ignored it and reduced over dim -1 instead.
        with self.assertRaises(Exception) as ctx:
            self.x.sum(dim=2 ** 40)
        self.assertNotIsInstance(ctx.exception, SystemError)

    def test_overflowing_positional_value_raises(self):
        with self.assertRaises(Exception):
            self.x.sum(2 ** 40)

    def test_keywords_that_do_exist_still_work(self):
        np.testing.assert_allclose(
            self.x.sum(dim=0).numpy(), self.x.numpy().sum(axis=0))
        np.testing.assert_allclose(
            self.x.sum(dim=0, keepdims=True).numpy(),
            self.x.numpy().sum(axis=0, keepdims=True))
        # `keepdim` is accepted as an alias of `keepdims`
        np.testing.assert_allclose(
            self.x.sum(dim=0, keepdim=True).numpy(),
            self.x.numpy().sum(axis=0, keepdims=True))

    def test_duplicate_value_for_one_parameter_is_rejected(self):
        with self.assertRaises(Exception):
            self.x.sum(0, dim=1)


class TestNonStdExceptionAtTheBoundary(unittest.TestCase):
    """A C++ exception outside the std hierarchy must not terminate CPython."""

    def test_custom_op_throwing_a_non_std_exception(self):
        # The generated bindings are extern "C" functions: an exception that
        # reaches that boundary calls std::terminate and the interpreter dies
        # with no traceback, so this has to run in a child.  ``run_in_subprocess``
        # asks for crash isolation, without which the child's abort trips
        # jittor's SIGCHLD handler and takes this session down too.
        proc = run_in_subprocess("""
from contextlib import ExitStack as _ProcessPolicyStack
import atexit as _process_policy_atexit
_process_policy_scopes = _ProcessPolicyStack()
_process_policy_atexit.register(_process_policy_scopes.close)
_process_policy_scopes.enter_context(jt.runtime.scope(use_cuda=0))
try:
    x = jt.code([1], "float32", [], cpu_src='throw 42;')
    x.sync()
    print("NO-RAISE")
except Exception:
    print("RAISED")
print("SURVIVED")
""")
        output = proc.stdout.decode("utf8", "replace")
        self.assertEqual(proc.returncode, 0, output)
        self.assertIn("RAISED", output)
        self.assertIn("SURVIVED", output)


class TestNanoStringOverloadMatching(unittest.TestCase):
    """A dtype parameter only matches something that names a dtype.

    ``is_type<NanoString>`` used to accept any string, any type, any callable,
    and any object with a ``.type`` attribute.  Such an argument won the
    NanoString overload and then failed inside the conversion -- and because
    ``matched_overload`` was set *before* the conversion ran, the binding
    reported it as an operator failure ("Something wrong... Could you please
    report this issue?") instead of listing the signatures it could not match.
    With PyTorch's ``Tensor.type()`` in the shim, every tensor carries a
    ``.type`` attribute and was a candidate dtype.
    """

    def setUp(self):
        self.x = jt.array(np.arange(4, dtype="float32"))

    def test_registered_non_unary_name_is_rejected(self):
        expect_error(
            lambda: jt.ops.unary(self.x, jt.NanoString("uniform")),
            exc_type=RuntimeError,
            match="ns.is_unary",
        )

    def test_function_is_not_a_dtype(self):
        def not_a_dtype():
            return None

        with self.assertRaises(Exception) as ctx:
            jt.ops.unary(self.x, not_a_dtype)
        self.assertIn("match none of its signatures", str(ctx.exception))

    def test_object_with_a_type_attribute_is_not_a_dtype(self):
        class HasType:
            type = float

        with self.assertRaises(Exception) as ctx:
            jt.ops.unary(self.x, HasType())
        self.assertIn("match none of its signatures", str(ctx.exception))

    def test_unknown_dtype_string_reports_the_argument(self):
        """The value, a Python-spelled signature, and no generated-file noise."""
        with self.assertRaises(TypeError) as ctx:
            jt.ops.unary(self.x, "not_a_real_dtype")
        text = str(ctx.exception)
        self.assertIn("match none of its signatures", text)
        self.assertIn("str 'not_a_real_dtype'", text)
        self.assertIn("unary(x: Var, op: dtype|str)", text)
        for noise in ("Not a valid call", "VarHolder*", "self\t= module", "pyjt_"):
            self.assertNotIn(noise, text)

    def test_getattr_is_not_run_on_arbitrary_objects(self):
        # ``PyObject_HasAttrString(obj, "type")`` ran a user ``__getattr__`` on
        # every overload probe and swallowed whatever it raised.
        class Probe:
            calls = 0

            def __getattr__(self, name):
                Probe.calls += 1
                raise ValueError("__getattr__ must not be reached")

        with self.assertRaises(Exception):
            jt.ops.unary(self.x, Probe())
        self.assertEqual(Probe.calls, 0)

    def test_the_dtype_spellings_that_do_work_still_work(self):
        self.assertEqual(str(self.x.cast("float64").dtype), "float64")
        self.assertEqual(str(self.x.cast(jt.float64).dtype), "float64")
        self.assertEqual(str(self.x.cast(np.float64).dtype), "float64")
        self.assertEqual(str(self.x.cast(np.dtype("float64")).dtype), "float64")
        self.assertEqual(str(self.x.cast(float).dtype), "float32")

        class Meta(type):
            pass

        # A class built by a custom metaclass used to arrive through the
        # "any callable" branch; it now arrives as a type object.
        float64 = Meta("float64", (), {})
        self.assertEqual(str(self.x.cast(float64).dtype), "float64")


class TestDataViewLifetime(unittest.TestCase):
    """``Var.data`` keeps the allocation it points at, not just the wrapper."""

    def test_view_survives_assign(self):
        # ``assign`` leaves the VarHolder in place and swaps a different Var
        # into it, releasing the old one -- and the numpy view's base was that
        # VarHolder, so it stayed alive while the memory under it was freed
        # and handed to the next allocation.
        size = 4096
        v = jt.array(np.arange(size, dtype="float32"))
        view = v.data
        expected = np.arange(size, dtype="float32")
        np.testing.assert_array_equal(view, expected)

        v.assign(jt.zeros(size, "float32"))
        v.sync()
        jt.gc()
        # Churn same-sized allocations so a freed block gets reused.
        for value in range(1, 33):
            filler = jt.full([size], float(value), "float32")
            filler.sync()
            del filler
        jt.gc()

        np.testing.assert_array_equal(view, expected)

    def test_view_survives_the_wrapper(self):
        size = 1024
        expected = np.arange(size, dtype="float32")
        v = jt.array(expected)
        view = v.data
        del v
        gc.collect()
        for value in range(1, 33):
            filler = jt.full([size], float(value), "float32")
            filler.sync()
            del filler
        jt.gc()
        np.testing.assert_array_equal(view, expected)

    def test_view_still_aliases_the_var(self):
        v = jt.array(np.zeros(8, dtype="float32"))
        view = v.data
        view[0] = 5.0
        np.testing.assert_array_equal(v.numpy()[0], np.float32(5.0))

if __name__ == "__main__":
    unittest.main()


class TestCrashIsolationSurvivesTheSigchldHandler(unittest.TestCase):
    """A child that dies by signal must fail the test, not delete the session.

    Jittor installs a process-level ``SIGCHLD`` handler that quick-exits the
    parent when a *direct* child dies from a signal. Every crash test in this
    file depends on the opposite: that a child can abort and be asserted on.
    Without ``crash_isolated`` the handler fires inside pytest and pytest
    vanishes mid-run with no output -- which reads as a broken runner rather
    than a failing test, and is what 6.C31 records.

    This case is the guard on that guard: it makes the child abort on purpose.
    If the isolation regresses, the whole session disappears here, in a test
    whose name says why.
    """

    def test_an_aborting_child_reports_its_signal_and_leaves_pytest_alive(self):
        proc = run_python_child(
            ["-c", "import os, signal; os.kill(os.getpid(), signal.SIGABRT)"],
            text=False, merge_stderr=True, timeout=300, crash_isolated=True)
        # The shell exits 128 + signo, so the crash is still assertable.
        self.assertEqual(proc.returncode, 128 + int(signal.SIGABRT))
        # Reaching this line at all is the other half of the assertion.
        self.assertTrue(True)
