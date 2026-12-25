"""Hook handles expose the key used for removal and reordering."""

import torch
from jittor._core.hooks import _RemovableHandle


def test_hook_ids_are_registry_keys():
    module = torch.nn.Linear(2, 2)
    weight = module.weight
    for owner, register, table in [
        (module, module.register_forward_pre_hook, "_forward_pre_hooks"),
        (module, module.register_forward_hook, "_forward_hooks"),
        (module, module.register_full_backward_hook, "_full_backward_hooks"),
        (module, module.register_state_dict_post_hook, "_state_dict_hooks"),
        (module, module.register_load_state_dict_pre_hook, "_load_state_dict_pre_hooks"),
        (weight, weight.register_post_accumulate_grad_hook, "_torch_post_accumulate_hooks"),
    ]:
        handle = register(lambda *args: None)
        hooks = getattr(owner, table)
        assert handle.id in hooks
        if owner is module:
            hooks.move_to_end(handle.id)
        handle.remove()
        handle.remove()
        assert handle.id not in hooks

    with weight.register_hook(lambda grad: grad) as handle:
        assert handle.id in weight._jittor_gradient_hooks.hooks
    assert handle.id not in weight._jittor_gradient_hooks.hooks
    removed = []
    with _RemovableHandle(lambda: removed.append(True)):
        pass
    assert removed == [True]
