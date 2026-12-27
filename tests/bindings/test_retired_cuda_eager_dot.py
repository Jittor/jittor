"""Verify retired duplicate _cuda_eager_dot pyjt binding stays removed."""
import jittor as jt


def test_cuda_eager_dot_binding_retired():
    assert not hasattr(jt.core, "_cuda_eager_dot")
