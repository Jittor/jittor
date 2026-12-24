"""Gradient dispatch must preserve operand order, snapshots and live grad mode."""

from collections import OrderedDict, namedtuple
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch
import weakref

import numpy as np

import jittor as jt
from jittor._core.flags import _output_requires_grad
from _helpers.device_types import instantiate_device_type_tests


class TestOutputRequiresGrad:
    def test_flat_operands(self, device):
        frozen = (jt.array([1.0]) + 1).stop_grad()
        active = (jt.array([2.0]) + 1).start_grad()
        for tensor in (frozen, active):
            tensor.sync()
            assert tensor.location() == ("cpu" if device == "cpu" else "device")

        for size in (0, 1, 2, 3, 4, 5):
            for bits in product((False, True), repeat=size):
                args = tuple(active if bit else frozen for bit in bits)
                expected = any(bits)
                assert _output_requires_grad(*args) is expected
                assert _output_requires_grad(args) is expected
                assert _output_requires_grad(list(args)) is expected

    def test_non_tensors(self, device):
        class Decoy:
            @property
            def requires_grad(self):
                raise AssertionError("only tensor flags are inspected")

        active = jt.array([1.0])
        frozen = jt.array([2.0]).stop_grad()
        for item in (None, 0, -1, 3.5, True, False, "text", object(), Decoy(), iter([active])):
            assert _output_requires_grad(item) is False
            assert _output_requires_grad(frozen, item, None) is False
            assert _output_requires_grad(active, item) is True

    def test_live_mode_and_parameter(self, device):
        param = jt.nn.Parameter(jt.array([1.0]))
        assert _output_requires_grad(param) is True
        with jt.no_grad():
            assert _output_requires_grad(param) is False
            with jt.enable_grad():
                assert _output_requires_grad((None, param)) is True
            assert _output_requires_grad({"param": param}) is False
        assert _output_requires_grad(param) is True
        with patch("jittor._core.flags.flags", SimpleNamespace(no_grad=1)):
            assert _output_requires_grad(param) is False
        param.requires_grad = False
        assert _output_requires_grad(param) is False

    def test_nested_containers(self, device):
        class Items(list):
            def __iter__(self):
                return iter((active,))

        class Pair(tuple):
            __hash__ = object.__hash__

            def __reversed__(self):
                raise AssertionError("container subclasses expand by forward iteration")

        class Mapping(dict):
            def values(self):
                return (active,)

        Record = namedtuple("Record", "left right")
        active = jt.array([1.0])
        frozen = jt.array([2.0]).stop_grad()
        assert _output_requires_grad([], (), {}, OrderedDict(), [(), [{}]]) is False
        assert _output_requires_grad({Pair((active,)): frozen}) is False
        for item in (Items(), Pair((active, frozen)), Mapping(), Record(active, None),
                     OrderedDict(a=active, b=frozen)):
            assert _output_requires_grad(item) is True
            assert _output_requires_grad(frozen, [({"a": item}, None)], frozen) is True

        deep = active
        for _ in range(1500):
            deep = [{"key": (deep,)}]
        assert _output_requires_grad(deep) is True
        active.stop_grad()
        assert _output_requires_grad(deep) is False

    def test_reverse_short_circuit_and_list_snapshot(self, device):
        seen = []

        class Probe(jt.Var):
            @property
            def requires_grad(self):
                seen.append(self.label)
                if self.label == "last":
                    items.clear()
                return int(self.label == "middle")

        def probe(label):
            tensor = Probe(np.array([1.0], dtype="float32"))
            tensor.label = label
            return tensor

        first, middle, last = map(probe, ("first", "middle", "last"))
        items = [first, middle, last]
        with jt.no_grad():
            assert _output_requires_grad(last) is False
        assert not seen
        assert _output_requires_grad(items) is True
        assert not items and seen == ["last", "middle"]
        for args in ((first, middle, last), ((first, middle, last),),
                     (first, {"a": middle, "b": [last]})):
            seen.clear()
            assert _output_requires_grad(*args) is True
            assert seen == ["last", "middle"]
        assert _output_requires_grad(middle) is True


    def test_destructive_pop_object_lifetime_parity(self, device):
        # Mutable list: releasing an already-visited element before inspecting
        # earlier elements matches the original pending.pop() stack lifetime.
        class ClearList(jt.Var):
            @property
            def requires_grad(self):
                items.clear()
                return False

        class InspectList(jt.Var):
            @property
            def requires_grad(self):
                return list_ref() is None

        items = [
            InspectList(np.array([1.0], dtype="float32")),
            ClearList(np.array([1.0], dtype="float32")),
        ]
        list_ref = weakref.ref(items[1])
        assert _output_requires_grad(items) is True

        # Dict subclass returning a temporary values() iterable: the temporary
        # iterable must not stay pinned across getter evaluations.
        class TempValuesDict(dict):
            def values(self):
                return [
                    InspectDict(np.array([1.0], dtype="float32")),
                    ClearDict(np.array([1.0], dtype="float32")),
                ]

        dict_ref_box = [None]

        class ClearDict(jt.Var):
            @property
            def requires_grad(self):
                dict_ref_box[0] = weakref.ref(self)
                return False

        class InspectDict(jt.Var):
            @property
            def requires_grad(self):
                return dict_ref_box[0] is not None and dict_ref_box[0]() is None

        assert _output_requires_grad(TempValuesDict()) is True
        # Multiple sibling containers share one stack without losing parity.
        frozen = jt.array([1.0]).stop_grad()
        active = jt.array([2.0]).start_grad()
        for active_pos in (0, 15, 31):
            siblings = tuple(
                [active] if idx == active_pos else [frozen]
                for idx in range(32)
            )
            assert _output_requires_grad(*siblings) is True
            assert _output_requires_grad(siblings) is True
        assert _output_requires_grad(*([frozen] for _ in range(32))) is False


instantiate_device_type_tests(TestOutputRequiresGrad, globals())
