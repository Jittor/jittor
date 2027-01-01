"""Lazy parameter materialization for the Torch module frontend."""

import math


class UninitializedTensorMixin:
    __slots__ = ()
    _torch_uninitialized = True


def make_uninitialized_buffer(torch):
    buffer = torch.nn.Buffer

    class UninitializedBuffer(UninitializedTensorMixin, buffer):
        __slots__ = ()
        cls_to_become = torch.Tensor

        def __new__(cls, requires_grad=False, device=None, dtype=None, persistent=True):
            data = torch.empty(0, device=device, dtype=dtype, requires_grad=requires_grad)
            return buffer.__new__(cls, data, persistent=persistent)

        @property
        def shape(self):
            raise RuntimeError("Cannot access the shape of an uninitialized buffer")

        def materialize(self, shape, device=None, dtype=None):
            self.data = torch.empty(
                shape, device=self.device if device is None else device,
                dtype=self.dtype if dtype is None else dtype,
            )
            self.__class__ = self.cls_to_become

        def __repr__(self):
            return "<UninitializedBuffer>"

    UninitializedBuffer.__module__ = "torch.nn.parameter"
    UninitializedBuffer.__qualname__ = "UninitializedBuffer"
    return UninitializedBuffer


def is_lazy(parameter):
    return isinstance(parameter, UninitializedTensorMixin)


class LazyModuleMixin:
    """Mixin for modules with lazily initialized parameters, matching ``torch.nn.modules.lazy.LazyModuleMixin``."""

    cls_to_become = None

    def has_uninitialized_params(self):
        for param in self._parameters.values():
            if is_lazy(param):
                return True
        for buf in self._buffers.values():
            if is_lazy(buf):
                return True
        return False

    def initialize_parameters(self, *args, **kwargs):
        raise NotImplementedError(
            f"initialize_parameters is not implemented for {type(self).__name__}"
        )

    def _infer_parameters(self, module, args, kwargs=None):
        if kwargs:
            self.initialize_parameters(*args, **kwargs)
        else:
            self.initialize_parameters(*args)
        if self.has_uninitialized_params():
            raise RuntimeError(
                f"module {type(self).__name__} has not been fully initialized"
            )
        if hasattr(self, "_initialize_hook"):
            self._initialize_hook.remove()
            delattr(self, "_initialize_hook")
        if hasattr(self, "_load_hook"):
            self._load_hook.remove()
            delattr(self, "_load_hook")
        if self.cls_to_become is not None:
            self.__class__ = self.cls_to_become


def make_uninitialized_parameter(torch):
    parameter = torch.nn.Parameter

    class UninitializedParameter(UninitializedTensorMixin, parameter):
        __slots__ = ()
        cls_to_become = parameter

        def __new__(cls, requires_grad=True, device=None, dtype=None):
            data = torch.empty(0, device=device, dtype=dtype)
            return parameter.__new__(cls, data, requires_grad)

        @property
        def shape(self):
            raise RuntimeError("Cannot access the shape of an uninitialized parameter")

        def numel(self):
            raise ValueError("Cannot use numel on an uninitialized parameter")

        def detach(self):
            raise ValueError("Cannot detach an uninitialized parameter")

        def materialize(self, shape, device=None, dtype=None):
            # Storage changes in place so optimizers constructed before the
            # first forward still own this parameter.
            self.data = torch.empty(
                shape, device=self.device if device is None else device,
                dtype=self.dtype if dtype is None else dtype,
            )
            self.__class__ = self.cls_to_become

        def __deepcopy__(self, memo):
            result = type(self)(self.requires_grad, self.device, self.dtype)
            memo[id(self)] = result
            return result

        def __repr__(self):
            return "<UninitializedParameter>"

    UninitializedParameter.__module__ = "torch.nn.parameter"
    UninitializedParameter.__qualname__ = "UninitializedParameter"
    return UninitializedParameter


def make_lazy_linear(torch, uninitialized_parameter):
    linear = torch.nn.Linear
    module = torch.nn.Module

    class LazyLinear(LazyModuleMixin, linear):
        __slots__ = ()
        cls_to_become = linear

        def __init__(self, out_features, bias=True, device=None, dtype=None):
            # The eager Jittor constructor initializes both dimensions. A lazy
            # layer owns real parameter holders before either input is known.
            module.__init__(self)
            self.in_features = 0
            self.out_features = out_features
            self.weight = uninitialized_parameter(device=device, dtype=dtype)
            if bias:
                self.bias = uninitialized_parameter(device=device, dtype=dtype)
            else:
                self.register_parameter("bias", None)
            self._initialize_hook = self.register_forward_pre_hook(
                self._infer_parameters, with_kwargs=True,
            )
            self._load_hook = self.register_load_state_dict_pre_hook(self._materialize_for_load)

        def has_uninitialized_params(self):
            return is_lazy(self.weight) or is_lazy(self.bias)

        def reset_parameters(self):
            if not self.has_uninitialized_params() and self.in_features:
                linear.reset_parameters(self)

        def initialize_parameters(self, input):
            features = input.shape[-1]
            with torch.no_grad():
                if is_lazy(self.weight):
                    self.weight.materialize((self.out_features, features))
                    if features and self.out_features:
                        torch.nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
                elif self.weight.shape[-1] != features:
                    raise AssertionError(
                        f"Input has {features} features, but the weight has {self.weight.shape[-1]}"
                    )
                if is_lazy(self.bias):
                    self.bias.materialize((self.weight.shape[0],))
                    bound = 1 / math.sqrt(features) if features else 0
                    torch.nn.init.uniform_(self.bias, -bound, bound)
            self.in_features = features

        def _infer_parameters(self, module, args, kwargs):
            self.initialize_parameters(*args, **kwargs)
            self._initialize_hook.remove()
            self._load_hook.remove()
            del self._initialize_hook, self._load_hook
            self.__class__ = self.cls_to_become
            if "input" in kwargs:
                return (kwargs["input"],), {}

        def _materialize_for_load(self, module, state, prefix, *args):
            for name in ("weight", "bias"):
                current = getattr(self, name)
                saved = state.get(prefix + name)
                if is_lazy(current) and saved is not None and not is_lazy(saved):
                    current.materialize(saved.shape)

    LazyLinear.__module__ = "torch.nn.modules.linear"
    LazyLinear.__qualname__ = "LazyLinear"
    return LazyLinear


def make_non_dynamically_quantizable_linear(torch):
    """Build ``torch.nn.modules.linear.NonDynamicallyQuantizableLinear``."""
    linear = torch.nn.Linear

    class NonDynamicallyQuantizableLinear(linear):
        pass

    NonDynamicallyQuantizableLinear.__module__ = "torch.nn.modules.linear"
    NonDynamicallyQuantizableLinear.__qualname__ = "NonDynamicallyQuantizableLinear"
    return NonDynamicallyQuantizableLinear
