"""ACL-only entry points use the build capability and the current mode."""
from types import SimpleNamespace
import warnings

import pytest
import jittor as jt

from jittor.backends.acl.kernels._soc import acl_enabled
from jittor.backends.acl.kernels.ops.adamw_op import fused_adamw_acl
from jittor.backends.acl.kernels.ops.fused_sgd_op import fused_sgd_acl
from jittor.backends.acl.kernels.ops.flashattention_op import scaled_dot_product_attention_acl


@pytest.mark.parametrize("has_acl", [False, True])
@pytest.mark.parametrize("use_cuda", [0, 1])
def test_acl_mode_requires_both_capability_and_active_device(has_acl, use_cuda):
    backend = SimpleNamespace(compiler=SimpleNamespace(has_acl=has_acl),
                              flags=SimpleNamespace(use_cuda=use_cuda))
    assert acl_enabled(backend) is (has_acl and bool(use_cuda))


def test_acl_kernels_refuse_cpu_without_deprecated_alias():
    with jt.runtime.scope(use_cuda=0), warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        p, m, v, g, step = (jt.ones((1,), dtype="float32") for _ in range(5))
        with pytest.raises(RuntimeError, match="requires the ACL backend"):
            fused_adamw_acl([p], [m], [v], [g], step, .01, .9, .99, 0., 1e-8)
        with pytest.raises(RuntimeError, match="requires the ACL backend"):
            fused_sgd_acl([p], [v], [g], .1, 0., 0., 0., False)
        assert scaled_dot_product_attention_acl(p, m, v) is None
