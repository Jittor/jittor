"""Cooperative mixin initialization through the actual compatibility frontend."""

from jittor._core.module import Module as NativeModule
from torch.nn import Module as _FrontendModule


class _ActivationMixin:
    def __init__(self, module_key):
        self.module_key = module_key
        self._thread_inf = {}
        self._unique_thread = True

    @property
    def unique_thread(self):
        return self._unique_thread


class _AdapterLike(_FrontendModule, _ActivationMixin):
    def __init__(self, module_key):
        # Mirrors Swift AdapterModule's original two-step initialization.
        super(_AdapterLike, self).__init__()
        super(_FrontendModule, self).__init__(module_key)


def test_module_base_forwards_explicit_args_to_following_mixin():
    instance = _AdapterLike("layer.key")

    assert instance.module_key == "layer.key"
    assert instance._thread_inf == {}
    assert instance.unique_thread is True
    assert instance._modules == {}
    assert instance._parameters == {}
    assert instance._buffers == {}


def test_plain_module_zero_arg_initialization_still_works():
    class PlainModule(_FrontendModule):
        def __init__(self):
            super(PlainModule, self).__init__()

    instance = PlainModule()
    assert instance._modules == {}
    assert instance._parameters == {}
    assert instance._buffers == {}


def test_explicit_mixin_initialization_keeps_existing_children():
    class WithChild(_FrontendModule, _ActivationMixin):
        def __init__(self):
            super().__init__()
            child = NativeModule()
            self.child = child
            modules = self._modules
            super(_FrontendModule, self).__init__(module_key="layer.keyword")
            assert self.child is child
            assert self._modules is modules
            assert self._modules["child"] is child

    instance = WithChild()
    assert instance.module_key == "layer.keyword"
    assert instance.unique_thread is True
