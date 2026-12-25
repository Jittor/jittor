"""Exercise the real Python ACL registry with host tensors and scoped providers."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch


@contextmanager
def acl_registry():
    from jittor._runtime import dispatch

    context = dispatch.dispatch_context

    def acl_context(*args, **kwargs):
        return context(*args, **kwargs)._replace(backend="acl", device_id=0)

    with ExitStack() as stack:
        stack.enter_context(patch.object(dispatch, "dispatch_context", acl_context))

        def register(key, provider):
            stack.enter_context(dispatch.override_kernel(key, "acl", provider))

        yield register
