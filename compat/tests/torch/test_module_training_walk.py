"""Live traversal and gradient ownership during repeated training steps."""

import os

import pytest

import jittor as jt
import torch
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.fixture
def device():
    name = os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(",")[0]
    with jt.flag_scope(use_cuda=int(name == "cuda")), forbid_backend_fallbacks():
        yield name
        jt.sync_all(True)


def test_repeated_train_visits_new_and_replaced_children():
    child = torch.nn.Dropout()
    seq = torch.nn.Sequential(child)
    root = torch.nn.Module()
    root.seq = seq
    root.train().train()
    child.eval()
    root.train()
    assert child.training
    seq[0] = torch.nn.Dropout().eval()
    root.extra = torch.nn.Dropout().eval()
    assert root.train() is root
    assert seq[0].training and root.extra.training
    root.eval().eval()
    seq.append(torch.nn.Dropout())
    root.eval()
    assert not seq[1].training


def test_repeated_train_preserves_overrides_and_shared_children():
    calls = []

    class Observer(torch.nn.Module):
        def train(self, mode=True):
            calls.append(mode)
            return super().train(mode)

    root = torch.nn.Module()
    root.left = root.right = Observer()
    root.train().train().eval().eval()
    assert calls == [True, True, False, False]
    root.left.train = lambda mode: calls.append(("instance", mode))
    root.eval()
    assert calls[-1] == ("instance", False)


def test_parameter_dict_changes_are_visible_to_clipping_and_zero_grad(device):
    root = torch.nn.Module()
    root.weights = torch.nn.ParameterDict()
    root.linear = torch.nn.Linear(2, 1, bias=False).to(device)
    p = root.linear.weight
    assert list(root.parameters()) == [p]
    q = torch.nn.Parameter(torch.ones(1, device=device))
    opt = torch.optim.AdamW([p, q])
    for populated in (False, True, False):
        if populated:
            root.weights["q"] = q
            root.weights["alias"] = p
        else:
            root.weights.clear()
        p.grad = torch.ones_like(p) * 3
        q.grad = torch.ones_like(q) * 4
        jt.sync([p.grad, q.grad])
        assert p.grad.location() == ("device" if device == "cuda" else "cpu")
        norm = torch.nn.utils.clip_grad_norm_(root.parameters(), 1.0)
        assert norm.item() == pytest.approx((18 + 16 * populated) ** 0.5)
        assert p.grad.sum().item() == pytest.approx(6 / (norm.item() + 1e-6))
        root.zero_grad()
        assert p.grad is None
        assert (q.grad is None) == populated
        if not populated:
            assert q.grad.item() == 4
    opt.zero_grad()


def test_named_walk_keeps_prefix_memo_and_live_child_replacement():
    root = torch.nn.Module()
    root.child = torch.nn.Linear(2, 1)
    memo = set()
    walk = root.named_modules(memo=memo)
    assert next(walk) == ("", root)
    root.child = torch.nn.Dropout()
    assert list(walk) == [("child", root.child)]
    assert memo == {root, root.child}
    assert list(root.named_modules(prefix="net")) == [
        ("net", root), ("net.child", root.child)]


def test_module_zero_grad_updates_all_current_optimizer_slots(device):
    module = torch.nn.Module()
    p = module.weight = torch.nn.Parameter(torch.ones(1, device=device))
    q = torch.nn.Parameter(torch.ones(1, device=device))
    opts = [torch.optim.AdamW([p, q]), torch.optim.SGD([q, p], lr=0.1)]
    p.grad = torch.ones_like(p)
    q.grad = torch.ones_like(q)
    for opt in opts:
        assert opt.find_grad(p) is p.grad
    module.zero_grad()
    for opt in opts:
        assert id(p) not in opt._grad_map
        group = opt.param_groups[0]
        assert group["grads"][next(i for i, v in enumerate(group["params"]) if v is p)] is None
        assert opt.find_grad(q) is q.grad
    assert p.grad is None
    assert q.grad.item() == 1


def test_repeated_train_follows_class_proxy():
    child = torch.nn.Dropout()

    class Proxy:
        @property
        def __class__(self):
            return type(child)

        def __getattr__(self, name):
            return getattr(child, name)

    root = torch.nn.Module()
    root.proxy = Proxy()
    root.train()
    child.eval()
    root.train()
    assert child.training


def test_repeated_train_fast_path_accepts_params_and_non_module_getattribute():
    from jittor.compat.torch.installers.nn.module_methods import _training_matches

    class ConfigLike:
        def __getattribute__(self, name):
            return object.__getattribute__(self, name)

    root = torch.nn.Module()
    root.linear = torch.nn.Linear(4, 2)
    root.config = ConfigLike()
    root.train()
    assert _training_matches(root, True)
    root.eval()
    assert _training_matches(root, False)


@pytest.mark.parametrize("method", ["_var_attrs", "_var_roles"])
def test_empty_parameter_dict_instance_override(method):
    module = torch.nn.ParameterDict()
    p = torch.nn.Parameter(torch.ones(1))
    entry = ("p", p) if method == "_var_attrs" else ("p", p, "parameter")
    setattr(module, method, lambda: [entry])
    p.grad = torch.ones_like(p)
    assert len(module.parameters()) == 1
    module.zero_grad()
    assert p.grad is None


def test_named_walk_prunes_a_memoized_subtree_and_keeps_duplicate_paths():
    root = torch.nn.Module()
    shared = torch.nn.Sequential(torch.nn.ReLU())
    root.left = root.right = shared
    list(root.named_parameters())  # Populate the traversal cache.
    memo = {shared}
    assert list(root.named_modules(memo=memo)) == [("", root)]
    assert memo == {root, shared}
    assert list(root.named_modules(remove_duplicate=False)) == [
        ("", root), ("left", shared), ("left.0", shared[0]),
        ("right", shared), ("right.0", shared[0]),
    ]
    walk = root.named_modules()
    assert next(walk) == ("", root)
    root.left = torch.nn.Dropout()
    assert list(walk) == [
        ("left", root.left), ("right", shared), ("right.0", shared[0]),
    ]
