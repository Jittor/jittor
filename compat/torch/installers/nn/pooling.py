"""Value-only Torch MaxPool2d. Kernels select Torch's tied maximum."""
import jittor as jt
from jittor._runtime.dispatch import try_dispatch
from jittor.nn.functional.pooling.entrypoints import _no_dilation


def _pair(value):
    return (value, value) if isinstance(value, int) else value


def max_pool2d(input=None, kernel_size=None, stride=None, padding=0, dilation=1,
               ceil_mode=False, return_indices=False, *, x=None):
    if input is None:
        input = x
    if not return_indices and _no_dilation(dilation):
        kernel = _pair(kernel_size)
        steps = kernel if stride is None else _pair(stride)
        result = try_dispatch('nn.max_pool2d.torch_values', input, kernel, steps, _pair(padding), ceil_mode)
        if result is not None:
            return result
    return jt.nn.max_pool2d(input, kernel_size, stride, padding, dilation=dilation,
                            ceil_mode=ceil_mode, return_indices=return_indices)


def _pool_execute(self, x):
    if self.op == 'maximum' and not self.return_indices:
        result = try_dispatch('nn.max_pool2d.torch_values', x, self.kernel_size, self.stride,
                              self.padding, self.ceil_mode)
        if result is not None:
            return result
    return jt.nn.Pool.execute(self, x)


def install(nn, functional):
    # Torch MaxPool2d owns an adapted Pool child. Preserve its hooks and its
    # regular module call when adapting the value selection for Torch.
    functional.max_pool2d = max_pool2d
    nn.Pool.execute = _pool_execute
