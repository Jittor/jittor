"""Native Module construction must not require the Torch compatibility runtime."""

from jittor._core.module import Module as NativeModule


def test_plain_module_retains_legacy_ignored_constructor_arguments():
    instance = NativeModule("legacy-name", ignored=True)
    assert instance._modules == {}
    assert instance._parameters == {}
    assert instance._buffers == {}
