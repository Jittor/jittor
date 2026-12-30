"""Tests for native jt.nn.Sequential attribute replacement and deletion."""

import collections
from collections import OrderedDict
import unittest

import numpy as np
import jittor as jt
from jittor import nn


class _Scale(jt.Module):
    def __init__(self, factor):
        super().__init__()
        self.weight = jt.array([float(factor)])

    def execute(self, x):
        return x * self.weight


class TestSequentialAttributes(unittest.TestCase):
    def test_setattr_replaces_named_child_in_place(self):
        first = _Scale(2.0)
        act = nn.ReLU()
        second = _Scale(3.0)
        seq = nn.Sequential(OrderedDict([("first", first), ("act", act), ("second", second)]))

        replacement = _Scale(5.0)
        setattr(seq, "first", replacement)

        self.assertIs(seq.first, replacement)
        self.assertIs(seq["first"], replacement)
        self.assertIs(seq.layers["first"], replacement)
        self.assertEqual(list(seq.keys()), ["first", "act", "second"])
        self.assertEqual([n for n, _ in seq.named_children()], ["first", "act", "second"])
        self.assertIs(dict(seq.named_children())["first"], replacement)
        self.assertNotIn("first", seq.__dict__)

        x = jt.array([-1.0, 2.0])
        np.testing.assert_allclose(seq(x).numpy(), np.array([0.0, 30.0], dtype=np.float32))
        param_names = [name for name, _ in seq.named_parameters()]
        self.assertEqual(param_names, ["first.weight", "second.weight"])
        self.assertEqual(float(dict(seq.named_parameters())["first.weight"].numpy()[0]), 5.0)

    def test_setattr_and_delattr_noncontiguous_numeric_and_named_keys(self):
        m0 = _Scale(2.0)
        m1 = _Scale(3.0)
        seq = nn.Sequential(m0, m1)

        delattr(seq, "0")
        self.assertEqual(list(seq.keys()), ["1"])
        self.assertFalse(hasattr(seq, "0"))

        # Numeric key "1" is now >= len(seq.layers) == 1, yet still exists in layers.
        m2 = _Scale(7.0)
        setattr(seq, "1", m2)
        self.assertIs(seq.layers["1"], m2)
        self.assertIs(getattr(seq, "1"), m2)
        np.testing.assert_allclose(seq(jt.array([2.0])).numpy(), np.array([14.0], dtype=np.float32))

        with self.assertRaises(AssertionError):
            setattr(seq, "1", 123)
        self.assertIs(seq.layers["1"], m2)

        # Assigning None preserves the registered key as a None placeholder.
        setattr(seq, "1", None)
        self.assertIsNone(seq.layers["1"])
        self.assertIsNone(getattr(seq, "1"))
        self.assertEqual(seq.named_children(), [])

        # Missing attribute deletion still raises AttributeError.
        with self.assertRaises(AttributeError):
            delattr(seq, "missing")

    def test_plain_attributes_buffers_and_hooks_preserved(self):
        seq = nn.Sequential(OrderedDict([("fc", _Scale(2.0))]))
        seq.tag = "metadata"
        self.assertEqual(seq.tag, "metadata")
        self.assertNotIn("tag", seq.layers)
        del seq.tag
        self.assertFalse(hasattr(seq, "tag"))

        # Deleting a shadowed non-persistent buffer clears buffer registration metadata.
        seq.register_buffer("foo", jt.array([1.0]), persistent=False)
        seq.add_module("foo", _Scale(3.0))
        del seq.foo
        self.assertNotIn("foo", seq.layers)
        self.assertNotIn("foo", seq.__dict__.get("_buffer_names", ()))
        self.assertNotIn("foo", seq.__dict__.get("_non_persistent_buffer_names", ()))
        seq.foo = jt.array([4.0])
        self.assertIn("foo", seq.state_dict())

        # Adding children named like internal hook attributes preserves registered hooks,
        # and deleting read-only descriptors fails atomically without removing children.
        hook_hits = []
        seq.register_forward_hook(lambda m, inp, out: hook_hits.append(1))
        fh_child = _Scale(1.0)
        seq.add_module("_forward_hooks", fh_child)
        with self.assertRaises(AttributeError):
            del seq._forward_hooks
        self.assertIs(seq.layers["_forward_hooks"], fh_child)
        # Deleting children named like non-descriptor internal state removes only the child
        # and leaves Module internal bookkeeping (__dict__["_hook_table_created"], checkpoint hooks, etc.) intact.
        sd_hits = []
        pre_hits = []
        post_hits = []
        seq.register_state_dict_post_hook(lambda m, sd, prefix, local_meta: sd_hits.append(prefix))
        seq.register_load_state_dict_pre_hook(
            lambda m, sd, prefix, local_meta, strict, missing, unexpected, err: pre_hits.append(prefix)
        )
        seq.register_load_state_dict_post_hook(lambda m, result: post_hits.append(1))
        for hook_attr in (
            "_hook_table_created",
            "_hook_meta",
            "_buffer_names",
            "_state_dict_hooks",
            "_load_state_dict_pre_hooks",
            "_load_state_dict_post_hooks",
            "_state_dict_hook_options",
        ):
            seq.add_module(hook_attr, _Scale(1.0))
            delattr(seq, hook_attr)
            self.assertNotIn(hook_attr, seq.layers)
            self.assertIn(hook_attr, seq.__dict__)
        self.assertTrue(seq.__dict__.get("_hook_table_created"))
        self.assertTrue(seq._has_hooks())
        sd = seq.state_dict()
        self.assertEqual(len(sd_hits), 1)
        seq.load_state_dict(sd)
        self.assertEqual(len(pre_hits), 1)
        self.assertEqual(len(seq.__dict__.get("_load_state_dict_post_hooks", {})), 1)
        p_child = _Scale(1.0)
        seq.add_module("_parameters", p_child)
        with self.assertRaises(AttributeError):
            del seq._parameters
        self.assertIs(seq.layers["_parameters"], p_child)
        seq(jt.array([2.0]))
        self.assertEqual(hook_hits, [1])

        # Deleting a child literally named "layers" preserves container storage.
        lseq = nn.Sequential(OrderedDict([("layers", _Scale(2.0))]))
        del lseq.layers
        self.assertEqual(len(lseq), 0)
        self.assertNotIn("layers", lseq.layers)

    def test_descriptor_backed_layers_subclass(self):
        class PropSeq(nn.Sequential):
            @property
            def layers(self):
                return self.__dict__["_backing_layers"]

            @layers.setter
            def layers(self, value):
                self.__dict__["_backing_layers"] = value

        seq = PropSeq(OrderedDict([("fc", _Scale(2.0)), ("tail", _Scale(3.0))]))
        self.assertIs(seq.fc, seq.layers["fc"])
        new_fc = _Scale(5.0)
        seq.fc = new_fc
        self.assertIs(seq.fc, new_fc)
        self.assertIs(seq.layers["fc"], new_fc)
        np.testing.assert_allclose(seq(jt.array([2.0])).numpy(), np.array([30.0], dtype=np.float32))
        del seq.fc
        self.assertEqual(list(seq.keys()), ["tail"])
        self.assertFalse(hasattr(seq, "fc"))

    def test_attr_descriptor_no_recursion_backing_preserved_userdict_and_is_train(self):
        import collections

        class AttrSeq(nn.Sequential):
            @property
            def layers(self):
                return self._store

            @layers.setter
            def layers(self, value):
                self._store = value

        aseq = AttrSeq(OrderedDict([("fc", _Scale(2.0))]))
        self.assertIs(aseq.fc, aseq._store["fc"])
        rep = _Scale(4.0)
        aseq.fc = rep
        self.assertIs(aseq.fc, rep)
        # Registering a child named "_store" must not delete the backing store attribute,
        # and insert() / del must preserve the backing store.
        store_child = _Scale(3.0)
        aseq.add_module("_store", store_child)
        self.assertIs(aseq.layers["_store"], store_child)
        self.assertIn("_store", aseq.__dict__)
        self.assertIs(aseq.__dict__["_store"], aseq.layers)
        del aseq._store
        self.assertNotIn("_store", aseq.layers)
        self.assertIs(aseq.__dict__["_store"], aseq.layers)
        aseq.add_module("_store", store_child)
        aseq.insert(0, _Scale(6.0))
        self.assertEqual(len(aseq), 3)

        # Reassigning descriptor backing storage without a same-named child keeps vars["_modules"] in sync,
        # and a copying layers.setter keeps vars["_modules"] pointing at the stored mapping.
        sync_seq = AttrSeq(OrderedDict([("layers", _Scale(2.0))]))
        sync_seq._store = collections.UserDict(sync_seq.layers)
        self.assertIs(vars(sync_seq)["_modules"], sync_seq.layers)
        del sync_seq.layers
        self.assertEqual(len(sync_seq._modules), 0)
        self.assertNotIn("layers", vars(sync_seq)["_modules"])

        class CopyLayersSeq(nn.Sequential):
            @property
            def layers(self):
                return self._store

            @layers.setter
            def layers(self, value):
                self._store = OrderedDict(value)

        cseq = CopyLayersSeq(OrderedDict([("layers", _Scale(2.0))]))
        cseq._modules = collections.UserDict(cseq.layers)
        self.assertIs(vars(cseq)["_modules"], cseq.layers)
        del cseq.layers
        self.assertNotIn("layers", vars(cseq)["_modules"])

        # Reserved Module attributes `is_train` and `training` must not be hijacked.
        tseq = nn.Sequential(OrderedDict([("is_train", _Scale(2.0)), ("training", _Scale(3.0))]))
        tseq.eval()
        self.assertFalse(tseq.is_training())
        tseq.training = True
        self.assertTrue(tseq.training)
        tseq.training = False
        self.assertFalse(tseq.training)
        tseq.train()
        self.assertTrue(tseq.is_training())
        self.assertIsInstance(tseq.layers["is_train"], _Scale)
        self.assertIsInstance(tseq.layers["training"], _Scale)

        # Non-dict MutableMapping (collections.UserDict) still supports setattr/delattr.
        class UserDictSeq(nn.Sequential):
            def __init__(self, *args):
                super().__init__(*args)
                self.layers = collections.UserDict(self.layers)

        useq = UserDictSeq(_Scale(2.0), _Scale(3.0))
        new_m0 = _Scale(5.0)
        setattr(useq, "0", new_m0)
        self.assertIs(useq.layers["0"], new_m0)
        self.assertIs(getattr(useq, "0"), new_m0)
        np.testing.assert_allclose(useq(jt.array([2.0])).numpy(), np.array([30.0], dtype=np.float32))
        delattr(useq, "0")
        self.assertEqual(list(useq.keys()), ["1"])


    def test_native_layers_child_shadowed_attr_and_descriptor_precedence(self):
        # P1 #1: native replacement of a child named "layers" preserves container storage.
        first = _Scale(2.0)
        second = _Scale(5.0)
        seq = nn.Sequential(OrderedDict([("layers", first)]))
        seq.layers = second
        self.assertIs(seq.layers["layers"], second)
        self.assertIs(seq.__dict__["_modules"], seq.layers)
        np.testing.assert_allclose(seq(jt.array([3.0])).numpy(), np.array([15.0], dtype=np.float32))
        with self.assertRaises(AssertionError):
            seq.layers = 123
        self.assertIs(seq.layers["layers"], second)
        del seq.layers
        self.assertEqual(len(seq.layers), 0)
        # Repeated deletion of child "layers" fails with AttributeError and preserves container.
        seq_rep = nn.Sequential(OrderedDict([("layers", first), ("tail", _Scale(3.0))]))
        del seq_rep.layers
        with self.assertRaises(AttributeError):
            del seq_rep.layers
        np.testing.assert_allclose(seq_rep(jt.array([2.0])).numpy(), np.array([6.0], dtype=np.float32))

        # Underscore-prefixed user attribute & buffer cleared consistently when replaced by child.
        s_priv = nn.Sequential()
        s_priv._head = _Scale(2.0)
        p2, p3 = _Scale(3.0), _Scale(5.0)
        s_priv.add_module("_head", p2)
        self.assertIs(s_priv._head, p2)
        s_priv._head = p3
        self.assertIs(s_priv._head, p3)
        np.testing.assert_allclose(s_priv(jt.array([2.0])).numpy(), np.array([10.0], dtype=np.float32))
        del s_priv._head
        self.assertFalse(hasattr(s_priv, "_head"))

        # Atomicity: failed mapping insertion preserves existing shadowed buffer & metadata.
        class RejectFooMap(collections.UserDict):
            def __setitem__(self, k, v):
                if k == "foo":
                    raise RuntimeError("reject foo")
                super().__setitem__(k, v)

        s_atom = nn.Sequential()
        s_atom.layers = RejectFooMap()
        buf = jt.array([9.0])
        s_atom.register_buffer("foo", buf, persistent=False)
        with self.assertRaises(RuntimeError):
            s_atom.add_module("foo", _Scale(2.0))
        self.assertIs(s_atom.foo, buf)
        self.assertIn("foo", s_atom.__dict__.get("_buffer_names", ()))

        # P1 #2: shadowed plain attribute is cleared on add_module / replacement so
        # attribute lookup, forward, and delattr remain consistent.
        s2 = nn.Sequential()
        s2.foo = _Scale(2.0)
        m2 = _Scale(3.0)
        m3 = _Scale(4.0)
        s2.add_module("foo", m2)
        self.assertIs(s2.foo, m2)
        self.assertNotIn("foo", s2.__dict__)
        s2.foo = m3
        self.assertIs(s2.foo, m3)
        np.testing.assert_allclose(s2(jt.array([2.0])).numpy(), np.array([8.0], dtype=np.float32))
        del s2.foo
        self.assertFalse(hasattr(s2, "foo"))

        # P1 #3: data descriptor on `layers` takes precedence over stale __dict__["layers"].
        class PropLayersSeq(nn.Sequential):
            @property
            def layers(self):
                return self._backing

            @layers.setter
            def layers(self, value):
                self._backing = value

        pseq = PropLayersSeq(OrderedDict([("head", _Scale(2.0))]))
        pseq.__dict__["layers"] = OrderedDict([("head", _Scale(99.0))])
        rep = _Scale(7.0)
        pseq.head = rep
        self.assertIs(pseq.head, rep)
        self.assertIs(pseq._backing["head"], rep)
        np.testing.assert_allclose(pseq(jt.array([2.0])).numpy(), np.array([14.0], dtype=np.float32))


    def test_setattr_registers_new_named_child_on_sequential_and_modulelist(self):
        # Regression for #19106: assigning a new Module attribute registers it
        # in layers/_modules while assigning None to a new name stays a plain attr.
        for container_cls in (nn.Sequential, nn.ModuleList):
            c = container_cls([_Scale(2.0)])
            extra = _Scale(3.0)
            c.extra = extra
            self.assertIs(c.extra, extra)
            self.assertIn("extra", c.layers)
            self.assertIs(c.layers["extra"], extra)
            self.assertIn("extra", dict(c.named_children()))
            self.assertIn("extra.weight", c.state_dict())
            self.assertNotIn("extra", c.__dict__)

            c._priv = nn.ReLU()
            self.assertIn("_priv", c.layers)

            c.placeholder = None
            self.assertNotIn("placeholder", c.layers)
            self.assertIsNone(c.placeholder)


if __name__ == "__main__":
    unittest.main()
