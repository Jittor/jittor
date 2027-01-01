"""Step and checkpoint hooks for Torch-owned optimizer classes."""

from collections import OrderedDict
from functools import wraps
from itertools import chain

from .profiler import record_function


_global_optimizer_pre_hooks = OrderedDict()
_global_optimizer_post_hooks = OrderedDict()


def _register(table, hook, prepend=False):
    from .installers.utilities import RemovableHandle

    handle = RemovableHandle(table)
    table[handle.id] = hook
    if prepend:
        table.move_to_end(handle.id, last=False)
    return handle


def register_optimizer_step_pre_hook(hook):
    return _register(_global_optimizer_pre_hooks, hook)


def register_optimizer_step_post_hook(hook):
    return _register(_global_optimizer_post_hooks, hook)


class OptimizerHooks:
    def _init_optimizer_hooks(self):
        self._optimizer_step_pre_hooks = OrderedDict()
        self._optimizer_step_post_hooks = OrderedDict()
        self._optimizer_state_dict_pre_hooks = OrderedDict()
        self._optimizer_state_dict_post_hooks = OrderedDict()
        self._optimizer_load_state_dict_pre_hooks = OrderedDict()
        self._optimizer_load_state_dict_post_hooks = OrderedDict()

        # Resolve the concrete step after installation, including user subclasses.
        cls = type(self)
        if not getattr(cls.step, "hooked", False):
            cls.step = self.profile_hook_step(cls.step)

    def register_step_pre_hook(self, hook):
        return _register(self._optimizer_step_pre_hooks, hook)

    def register_step_post_hook(self, hook):
        return _register(self._optimizer_step_post_hooks, hook)

    def register_state_dict_pre_hook(self, hook, prepend=False):
        return _register(self._optimizer_state_dict_pre_hooks, hook, prepend)

    def register_state_dict_post_hook(self, hook, prepend=False):
        return _register(self._optimizer_state_dict_post_hooks, hook, prepend)

    def register_load_state_dict_pre_hook(self, hook, prepend=False):
        return _register(self._optimizer_load_state_dict_pre_hooks, hook, prepend)

    def register_load_state_dict_post_hook(self, hook, prepend=False):
        return _register(self._optimizer_load_state_dict_post_hooks, hook, prepend)

    def _optimizer_step_code(self):
        """Profiler callback point after lazy optimizer state initialization."""

    @staticmethod
    def profile_hook_step(func):
        @wraps(func)
        def step(*args, **kwargs):
            optimizer = args[0]
            with record_function(f"Optimizer.step#{type(optimizer).__name__}.step"):
                for hook in chain(_global_optimizer_pre_hooks.values(),
                                  optimizer._optimizer_step_pre_hooks.values()):
                    replacement = hook(optimizer, args, kwargs)
                    if replacement is not None:
                        if not isinstance(replacement, tuple) or len(replacement) != 2:
                            raise RuntimeError(
                                f"{func} must return None or a tuple of "
                                f"(new_args, new_kwargs), but got {replacement}."
                            )
                        args, kwargs = replacement
                result = func(*args, **kwargs)
                optimizer._optimizer_step_code()
                for hook in chain(optimizer._optimizer_step_post_hooks.values(),
                                  _global_optimizer_post_hooks.values()):
                    hook(optimizer, args, kwargs)
                return result

        step.hooked = True
        return step
