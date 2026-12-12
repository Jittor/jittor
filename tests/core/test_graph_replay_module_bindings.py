"""Module binding guards accept callables without executing their bodies."""

import jittor as jt
from jittor._runtime.graph_replay import _ModuleBindings


def test_plain_function_bindings_do_not_query_a_missing_training_attribute():
    def function(*args):
        raise AssertionError("binding guards must not execute the function")

    bindings = _ModuleBindings(function)
    assert bindings.valid()
    assert bindings.entries[0][1] is False


def test_callable_object_bindings_do_not_require_module_training_attributes():
    class Callable:
        def __call__(self, *args):
            raise AssertionError("binding guards must not execute the callable")

    function = Callable()
    bindings = _ModuleBindings(function)
    assert bindings.valid()
    assert bindings.entries[0][1] is False


def test_default_module_bindings_keep_the_fast_training_guard():
    class Module(jt.Module):
        def execute(self, *args):
            raise AssertionError("binding guards must not execute the Module")

    module = Module()
    bindings = _ModuleBindings(module)
    assert bindings.valid()
    assert bindings.entries[0][1] is True
    module.eval()
    assert not bindings.valid()
    module.train()
    assert bindings.valid()


def test_custom_module_training_query_remains_dynamic():
    class Module(jt.Module):
        def __init__(self):
            self.custom_training = False

        def is_training(self):
            return self.custom_training

        def execute(self, *args):
            raise AssertionError("binding guards must not execute the Module")

    module = Module()
    bindings = _ModuleBindings(module)
    assert bindings.valid()
    assert bindings.entries[0][1] is False
    module.custom_training = True
    assert not bindings.valid()
    module.custom_training = False
    assert bindings.valid()


def test_custom_callable_training_query_remains_dynamic():
    class Callable:
        def __init__(self):
            self.custom_training = False

        def is_training(self):
            return self.custom_training

        def __call__(self, *args):
            raise AssertionError("binding guards must not execute the callable")

    function = Callable()
    bindings = _ModuleBindings(function)
    assert bindings.valid()
    assert bindings.entries[0][1] is False
    function.custom_training = True
    assert not bindings.valid()
    function.custom_training = False
    assert bindings.valid()
