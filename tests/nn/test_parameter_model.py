# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
#
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""One definition of "what is a parameter", and five views over it.

``parameters``, ``named_parameters``, ``state_dict``, ``named_buffers`` and
``_buffers`` were five transcriptions of the same depth-first walk, and they had
drifted:

* ``parameters`` de-duplicated by ``id`` while ``named_parameters``
  de-duplicated by NAME -- which does not de-duplicate a tied weight at all,
  because its two names differ. So a model whose two layers share a weight told
  the optimizer one parameter count and transformers/peft another.
* ``state_dict`` de-duplicated by ``id``, so only one of a tied weight's names
  reached the checkpoint, and which one depended on ``__dict__`` order.
* ``_parameters`` and ``_buffers`` both returned every Var the module owned, so
  neither of them actually said anything.
* ``parameters`` and ``state_dict`` were queries that RENAMED the Vars they
  returned, guarded by a string-length test, so a parameter's name -- and every
  key of a checkpoint -- depended on which level of the tree someone had called
  ``parameters()`` from first.

The reference for all of it is torch, whose answers are quoted in each test.
"""

import unittest

import numpy as np

import jittor as jt


class _Tied(jt.Module):
    """``b`` shares ``a``'s weight, the tied-embedding shape of every LM."""

    def __init__(self):
        self.a = jt.nn.Linear(2, 2, bias=False)
        self.b = jt.nn.Linear(2, 2, bias=False)
        self.b.weight = self.a.weight
        self.c = jt.nn.Linear(2, 2, bias=False)

    def execute(self, x):
        return self.c(self.b(self.a(x)))


class _Inner(jt.Module):
    def __init__(self):
        self.w = jt.ones((2,))

    def execute(self, x):
        return x * self.w


class _Outer(jt.Module):
    def __init__(self):
        self.inner = _Inner()

    def execute(self, x):
        return self.inner(x)


class TestTiedWeights(unittest.TestCase):

    def test_parameters_and_named_parameters_agree(self):
        m = _Tied()
        ps = m.parameters()
        nps = m.named_parameters()
        self.assertEqual(len(ps), len(nps))
        self.assertEqual([id(p) for p in ps], [id(p) for _, p in nps])
        # torch: ['a.weight', 'c.weight'] -- the tied Var under its first name.
        self.assertEqual([n for n, _ in nps], ["a.weight", "c.weight"])

    def test_the_optimizer_and_the_checkpoint_see_the_same_vars(self):
        """The set a training step updates is the set a checkpoint carries.

        Not the same *counts*: state_dict has a key per name, so a tied weight
        has two of them. The Vars behind them have to be one set.
        """
        m = _Tied()
        opt = jt.optim.SGD(m.parameters(), lr=0.1)
        optimized = {id(p) for pg in opt.param_groups for p in pg["params"]}
        checkpointed = {id(v) for v in m.state_dict().values()}
        from_named = {id(p) for _, p in m.named_parameters()}
        self.assertEqual(optimized, checkpointed)
        self.assertEqual(optimized, from_named)

    def test_an_aggregate_over_named_parameters_does_not_double_count(self):
        """``sum(p.numel() for _, p in model.named_parameters())``.

        That is how transformers reports a model's size and how a trainer builds
        its parameter list. With name-keyed de-duplication the tied weight was
        counted once per name: 8 for a model holding 4 numbers.
        """
        m = _Tied()
        self.assertEqual(sum(p.numel() for _, p in m.named_parameters()), 8)

    def test_state_dict_keeps_every_name_of_a_tied_weight(self):
        """torch's keys here are a.weight, b.weight, c.weight."""
        m = _Tied()
        keys = list(m.state_dict().keys())
        self.assertEqual(sorted(keys), ["a.weight", "b.weight", "c.weight"])
        sd = m.state_dict()
        self.assertIs(sd["a.weight"], sd["b.weight"])

    def test_a_reloaded_tied_checkpoint_still_ties(self):
        m = _Tied()
        m.a.weight.assign(jt.ones((2, 2)) * 3)
        state = {k: v.numpy() for k, v in m.state_dict().items()}
        m2 = _Tied()
        m2.load_state_dict(state)
        np.testing.assert_allclose(m2.a.weight.numpy(), 3.0)
        self.assertIs(m2.a.weight, m2.b.weight)


class TestQueriesDoNotRename(unittest.TestCase):
    """A query must not mutate the model it is asked about."""

    def _names(self, model):
        return [v.name() for v in [model.inner.w]]

    def test_parameters_leaves_the_var_name_alone(self):
        a = _Outer()
        before = a.inner.w.name()
        a.parameters()
        a.inner.parameters()
        a.state_dict()
        self.assertEqual(a.inner.w.name(), before)

    def test_the_name_does_not_depend_on_where_the_query_started(self):
        """It used to: the write-back fired only when the new path was LONGER.

        Calling ``outer.parameters()`` first stamped ``inner.w`` with
        ``"inner.w"``; calling ``outer.inner.parameters()`` first stamped it with
        ``"w"``, and the later, longer path then overwrote it while the shorter
        one could not. So the name -- and every checkpoint key derived from it --
        was a function of call order.
        """
        root_first = _Outer()
        root_first.parameters()
        root_first.inner.parameters()

        leaf_first = _Outer()
        leaf_first.inner.parameters()
        leaf_first.parameters()

        self.assertEqual(root_first.inner.w.name(), leaf_first.inner.w.name())

    def test_names_come_from_the_traversal_path(self):
        m = _Outer()
        self.assertEqual([n for n, _ in m.named_parameters()], ["inner.w"])
        self.assertEqual([n for n, _ in m.inner.named_parameters()], ["w"])


class TestBatchNormBuffers(unittest.TestCase):
    """jittor's own BatchNorm went around ``register_buffer``.

    It tagged the Var (``object.__setattr__(buf, "is_buffer", True)``) instead of
    recording the NAME on the module -- and the tag does not survive the Var being
    replaced, which is what a checkpoint load, a dtype cast or a hand-written
    reset does. That is precisely the failure mode the name set exists to prevent.
    """

    def test_the_buffers_are_registered_by_name(self):
        bn = jt.nn.BatchNorm(4)
        self.assertEqual(
            sorted(bn.__dict__.get("_buffer_names", ())),
            ["num_batches_tracked", "running_mean", "running_var"])

    def test_reassigning_running_mean_does_not_make_it_trainable(self):
        bn = jt.nn.BatchNorm(4)
        bn.running_mean = jt.zeros(4)
        names = [n for n, _ in bn.named_parameters()]
        self.assertEqual(names, ["weight", "bias"])
        self.assertNotIn(id(bn.running_mean), {id(p) for p in bn.parameters()})
        self.assertIn("running_mean", [n for n, _ in bn.named_buffers()])

    def test_a_reassigned_buffer_stays_out_of_the_optimizer(self):
        """The reachable harm: weight decay on the running statistics."""
        bn = jt.nn.BatchNorm(4)
        bn.running_mean = jt.ones(4)
        opt = jt.optim.SGD(bn.parameters(), lr=0.1, weight_decay=0.5)
        touched = {id(p) for pg in opt.param_groups for p in pg["params"]}
        self.assertNotIn(id(bn.running_mean), touched)

    def test_buffers_and_parameters_partition_the_vars(self):
        bn = jt.nn.BatchNorm(4)
        params = set(bn._parameters.keys())
        buffers = set(bn._buffers.keys())
        self.assertEqual(params, {"weight", "bias"})
        self.assertEqual(buffers,
                         {"running_mean", "running_var", "num_batches_tracked"})
        self.assertEqual(params & buffers, set())

    def test_non_persistent_buffers_are_buffers_but_not_state(self):
        bn = jt.nn.BatchNorm(4)
        self.assertIn("num_batches_tracked", [n for n, _ in bn.named_buffers()])
        self.assertNotIn("num_batches_tracked", bn.state_dict())


class TestViewsAgree(unittest.TestCase):
    """Every view is the same traversal filtered differently."""

    class _Mixed(jt.Module):
        def __init__(self):
            self.weight = jt.ones((2, 2))
            self.register_buffer("kept", jt.zeros(2))
            self.register_buffer("temp", jt.zeros(2), persistent=False)
            self.child = jt.nn.BatchNorm(3)

        def execute(self, x):
            return x

    def test_state_is_parameters_plus_persistent_buffers(self):
        m = self._Mixed()
        state = set(m.state_dict().keys())
        params = {n for n, _ in m.named_parameters()}
        buffers = {n for n, _ in m.named_buffers()}
        self.assertEqual(state - params, {"kept", "child.running_mean",
                                          "child.running_var"})
        self.assertTrue(state - params <= buffers)
        self.assertEqual(params & buffers, set())

    def test_a_plain_var_attribute_is_neither(self):
        m = self._Mixed()
        every = {n for n, _ in m._named_vars("parameters")} | \
                {n for n, _ in m._named_vars("buffers")}
        self.assertEqual(
            every,
            {"weight", "kept", "temp",
             "child.weight", "child.bias", "child.running_mean",
             "child.running_var", "child.num_batches_tracked"})

    def test_the_private_traversal_backs_all_of_them(self):
        m = self._Mixed()
        self.assertEqual(m.named_parameters(), m._named_vars("parameters"))
        self.assertEqual(m.named_buffers(), m._named_vars("buffers"))
        self.assertEqual([v for _, v in m._named_vars("parameters")],
                         m.parameters())

    def test_explicitly_registered_underscore_buffers_and_parameters(self):
        m = jt.Module()
        mask = jt.ones((2,))
        temp = jt.zeros((2,))
        plain = jt.ones((2,)) * 5.0
        m.register_buffer("_mask", mask)
        m.register_buffer("_temp", temp, persistent=False)
        m._plain = plain
        buffers = dict(m.named_buffers())
        self.assertIn("_mask", buffers)
        self.assertIs(buffers["_mask"], mask)
        self.assertIn("_temp", buffers)
        self.assertIs(buffers["_temp"], temp)
        self.assertNotIn("_plain", buffers)
        self.assertIn("_mask", m._buffers)
        self.assertIn("_temp", m._buffers)
        sd = m.state_dict()
        self.assertIn("_mask", sd)
        self.assertNotIn("_temp", sd)
        self.assertNotIn("_plain", sd)
        self.assertNotIn("_plain", dict(m.named_parameters()))
        m.load_state_dict({"_mask": np.array([7.0, 8.0], dtype="float32")})
        np.testing.assert_allclose(m._mask.numpy(), [7.0, 8.0])
        explicit_param = jt.array([9.0])
        m._parameters["_explicit_w"] = explicit_param
        self.assertIs(dict(m.named_parameters())["_explicit_w"], explicit_param)
        self.assertIs(m.state_dict()["_explicit_w"], explicit_param)


class _Scale(jt.Function):
    """A Function holds no parameters; its ``dfs`` does not visit it at all."""

    def execute(self, x):
        return x * 2

    def grad(self, g):
        return g * 2


class _Tree(jt.Module):
    def __init__(self):
        self.stem = jt.nn.Linear(2, 3)
        self.body = jt.nn.Sequential(jt.nn.Linear(3, 3), jt.nn.ReLU(),
                                     jt.nn.Sequential(jt.nn.Linear(3, 4)))
        self.scale = _Scale()
        self.head = jt.nn.Linear(4, 1)


def _dfs_views(module):
    """named_modules / named_parameters as `dfs` itself visits them."""
    modules, params, names = [], [], []
    def callback(parents, k, v, n):
        names.append(str(k))
        prefix = ".".join(names[1:])
        modules.append((prefix, v))
        for key, var, role in v._var_roles():
            if role == "parameter":
                params.append((prefix + "." + key if prefix else key, var))
    def callback_leave(parents, k, v, n):
        names.pop()
    module.dfs([], "", callback, callback_leave)
    return modules, params


class TestLazyTraversal(unittest.TestCase):
    """The views walk the tree as they are consumed, in `dfs`'s order.

    ``next(model.parameters())`` is how Hugging Face and diffusers read a
    model's dtype and device, several times per forward; building every name
    of every Var first cost a millisecond per read on a diffusion UNet.
    """

    def test_the_lazy_views_visit_what_dfs_visits(self):
        m = _Tree()
        modules, params = _dfs_views(m)
        self.assertEqual([(n, id(v)) for n, v in m.named_modules()],
                         [(n, id(v)) for n, v in modules])
        self.assertEqual([(n, id(v)) for n, v in m.named_parameters()],
                         [(n, id(v)) for n, v in params])
        self.assertNotIn("scale", [n for n, _ in m.named_modules()])

    def test_partial_parameter_walk_does_not_inspect_or_cache_the_tail(self):
        class Tail(jt.Module):
            def dfs(self, *args, **kwargs):
                raise AssertionError("the consumer stopped before this subtree")

        m = _Tree()
        m.head = Tail()
        self.assertEqual(next(m._iter_named_vars())[0], "stem.weight")
        self.assertNotIn("_jt_var_mods_cache", vars(m))

    def test_parameter_walk_tracks_replaced_children_after_resuming(self):
        for warm in (False, True):
            m = _Tree()
            if warm:
                list(m._iter_named_vars())
            it = m._iter_named_vars()
            first = next(it)
            m.head = jt.nn.Linear(4, 2)
            items = [first, *it]
            self.assertIs(dict(items)["head.weight"], m.head.weight)
            _, expected = _dfs_views(m)
            self.assertEqual([(k, id(v)) for k, v in items],
                             [(k, id(v)) for k, v in expected])

    def test_sequential_walk_reads_pending_slots_on_resume(self):
        for named in (False, True):
            m = jt.nn.Sequential(jt.nn.Linear(2, 2), jt.nn.Linear(2, 2),
                                 jt.nn.Linear(2, 2))
            it = m._iter_named_vars() if named else m._iter_param_vars()
            first = next(it)
            replacement = jt.nn.Linear(2, 3)
            m[1] = replacement
            del m[2]
            items = [first, *it]
            values = [v for _, v in items] if named else items
            self.assertEqual([id(v) for v in values],
                             [id(m[0].weight), id(m[0].bias),
                              id(replacement.weight), id(replacement.bias)])
            if named:
                self.assertEqual([k for k, _ in items],
                                 ["0.weight", "0.bias", "1.weight", "1.bias"])

    def test_parameter_walk_skips_removed_siblings_and_new_cycles(self):
        m = _Tree()
        it = m._iter_named_vars()
        first = next(it)
        del m.scale
        m.head = m
        try:
            keys = [k for k, _ in [first, *it]]
            self.assertTrue(any(k.startswith("body.") for k in keys))
            self.assertTrue(all(k.startswith(("stem.", "body.")) for k in keys))
        finally:
            del m.head

    def test_pending_children_do_not_keep_replaced_weights_alive(self):
        import gc
        import weakref

        model = _Tree()
        old = weakref.ref(model.head)
        items = model._iter_named_vars()
        self.assertEqual(next(items)[0], "stem.weight")
        model.head = model.stem
        gc.collect()
        self.assertIsNone(old())
        self.assertNotIn("head.weight", dict(items))
        paths = dict(model._iter_named_vars(remove_duplicate=False))
        self.assertIs(paths["head.weight"], paths["stem.weight"])

    def test_the_first_parameter_does_not_walk_the_rest(self):
        m = _Tree()
        seen = []
        original = jt.Module._var_roles
        def counting(module):
            seen.append(module)
            return original(module)
        jt.Module._var_roles = counting
        try:
            name, _ = next(m._iter_named_vars("parameters"))
        finally:
            jt.Module._var_roles = original
        self.assertEqual(name, "stem.weight")
        self.assertEqual(seen, [m, m.stem])


if __name__ == "__main__":
    unittest.main()
