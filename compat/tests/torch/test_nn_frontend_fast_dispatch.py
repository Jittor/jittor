"""Regression tests for nn_frontend LayerInitializer, external_objects, and module_setattr fast paths."""
import pytest
import torch
import torch.nn as nn


def test_external_objects_primitive_fast_bypass_and_container_traversal():
    """Primitive-only args return empty set without allocating; containers/modules stay protected."""
    owner = nn.Module._nn_frontend_owner

    ext_prim = owner.external_objects((64, 128, True, "zeros", 1e-5, None), {"bias": False})
    assert len(ext_prim) == 0

    t = torch.randn(4, 4)
    p = nn.Parameter(torch.randn(4, 4))
    sub = nn.Linear(4, 4)
    holder = [t, {"p": p, "m": sub, "n": 42}]
    ext = owner.external_objects((holder,), {"extra": (sub,)})
    assert id(holder) in ext
    assert id(t) in ext
    assert id(p) in ext
    assert id(sub) in ext
    assert id(sub.weight) in ext


def test_layer_initializer_fast_bind_parity_and_errors():
    """Fast argument extraction preserves dtype/device/_freeze/sync/padding_mode and TypeError parity."""
    lin_f16 = nn.Linear(8, 4, bias=True, device="cpu", dtype=torch.float16)
    assert lin_f16.weight.dtype == torch.float16
    assert lin_f16.weight.device.type == "cpu"

    lin_pos = nn.Linear(8, 4, False, "cpu", torch.bfloat16)
    assert lin_pos.weight.dtype == torch.bfloat16
    assert lin_pos.bias is None

    # Duplicate positional + keyword argument must still raise TypeError
    with pytest.raises(TypeError):
        nn.Linear(8, 4, True, bias=False)

    # Unexpected keyword argument must still raise TypeError
    with pytest.raises(TypeError):
        nn.Linear(8, 4, nonexistent_kw=123)

    # Embedding _freeze handling (both keyword and default)
    emb_frozen = nn.Embedding(10, 4, _freeze=True)
    assert not emb_frozen.weight.requires_grad
    emb_train = nn.Embedding(10, 4)
    assert emb_train.weight.requires_grad

    # BatchNorm Torch-order positional contract and sync kwarg rejection
    bn_default = nn.BatchNorm2d(4)
    assert not hasattr(bn_default, "sync") and not bn_default._sync
    assert bn_default.num_batches_tracked is not None
    assert bn_default.num_batches_tracked.dtype == torch.int64
    with pytest.raises(TypeError, match="sync"):
        nn.BatchNorm2d(4, sync=True)
    bn_no_track = nn.BatchNorm2d(4, 1e-5, 0.1, True, False)
    assert bn_no_track.training is True and bn_no_track.track_running_stats is False
    assert bn_no_track.running_mean is None and bn_no_track.running_var is None

    # ConvTranspose padding_mode torch-only kwarg
    ct_ok = nn.ConvTranspose2d(4, 4, 3, padding_mode="zeros")
    assert ct_ok.padding_mode == "zeros"
    with pytest.raises(ValueError, match="padding mode"):
        nn.ConvTranspose2d(4, 4, 3, padding_mode="reflect")

    # GroupNorm & InstanceNorm partial initializers
    gn = nn.GroupNorm(2, 4, dtype=torch.float16)
    assert gn.weight.dtype == torch.float16
    inst = nn.InstanceNorm2d(4, affine=True, track_running_stats=True)
    assert inst.running_mean is not None
    assert inst.num_batches_tracked is not None


def test_module_setattr_primitive_none_parameter_buffer_and_sequential():
    """Fast module_setattr preserves ordering, Sequential checks, buffers, Parameters, and None."""
    class Dummy(nn.Module):
        def __init__(self):
            super().__init__()
            self.mid_block = None
            self.first = nn.Linear(4, 4)
            self.scalar = 7
            self.flag = True
            self.label = "ok"
            self.register_buffer("buf", torch.zeros(4))
            self.mid_block = nn.Linear(4, 4)

    m = Dummy()
    assert m.scalar == 7 and m.flag is True and m.label == "ok"
    # mid_block was assigned None first, then a real Module later -> ordered after first
    child_names = [n for n, _ in m.named_children()]
    assert child_names == ["first", "mid_block"]

    from collections import OrderedDict
    seq = nn.Sequential(OrderedDict([("fc", nn.Linear(4, 4)), ("act", nn.ReLU())]))
    with pytest.raises(TypeError):
        setattr(seq, "fc", 123)
    setattr(seq, "fc", None)
    assert seq._modules["fc"] is None


def test_sequential_and_modulelist_preserve_shared_child_identities():
    """Large ModuleList/Sequential trees preserve exact external child & parameter identities."""
    layers = [nn.Linear(16, 16, bias=False) for _ in range(16)]
    orig_weights = [l.weight for l in layers]
    ml = nn.ModuleList(layers)
    seq = nn.Sequential(*layers)
    for i, l in enumerate(layers):
        assert ml[i] is l
        assert seq[i] is l
        assert ml[i].weight is orig_weights[i]


def test_ordinary_module_layers_attribute_and_unhashable_metaclass_primitives():
    """P1-1 & P2-1: Ordinary modules with `layers` attr and unhashable metaclass subclasses work cleanly."""
    class ModelIntLayers(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = 12
            self.enabled = True

    m1 = ModelIntLayers()
    assert m1.layers == 12 and m1.enabled is True

    class ModelListLayers(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(4, 4)])
            self.enabled = True

    m2 = ModelListLayers()
    assert len(m2.layers) == 1 and m2.enabled is True

    class UnhashableMeta(type):
        __hash__ = None

    class SpecialInt(int, metaclass=UnhashableMeta):
        pass

    val = SpecialInt(7)
    m1.special = val
    assert m1.special == 7
    owner = nn.Module._nn_frontend_owner
    ext = owner.external_objects((val,), {"k": val})
    assert id(val) in ext


def test_falsey_and_raising_bool_container_subclasses_preserve_external_objects():
    """P1-2: Falsey or __bool__-raising dict/list/tuple subclasses still traverse and protect children."""
    class FalseList(list):
        def __bool__(self):
            return False

    class RaisingDict(dict):
        def __bool__(self):
            raise RuntimeError("should not call __bool__")

    class FalseTuple(tuple):
        def __bool__(self):
            return False

    child1 = nn.Linear(4, 4, dtype=torch.float16)
    w1 = child1.weight
    child2 = nn.Linear(4, 4, dtype=torch.float16)
    w2 = child2.weight
    child3 = nn.Linear(4, 4, dtype=torch.float16)
    w3 = child3.weight

    owner = nn.Module._nn_frontend_owner
    ext = owner.external_objects(
        (FalseList([child1]), RaisingDict({"c": child2}), FalseTuple((child3,))),
        {},
    )
    assert id(child1) in ext and id(w1) in ext
    assert id(child2) in ext and id(w2) in ext
    assert id(child3) in ext and id(w3) in ext

    # End-to-end ModuleList construction with falsey container must keep child identity & float16 dtype
    ml = nn.ModuleList(FalseList([child1]))
    assert ml[0] is child1
    assert ml[0].weight is w1
    assert ml[0].weight.dtype == torch.float16


def test_layer_initializer_extract_init_options_direct_on_groupnorm_and_batchnorm():
    """P2-2: Directly exercise LayerInitializer._extract_init_options on GroupNorm & BatchNorm."""
    from jittor.compat.torch.nn_frontend import LayerInitializer

    assert isinstance(nn.GroupNorm._orig_gn_init, LayerInitializer)
    assert isinstance(nn.BatchNorm2d._orig_bn_init, LayerInitializer)
    assert isinstance(vars(nn.Conv2d)["__init__"], LayerInitializer)

    # Positional dtype & device on GroupNorm(num_groups, num_channels, eps, affine, device, dtype)
    gn_pos = nn.GroupNorm(2, 4, 1e-5, True, "cpu", torch.float16)
    assert gn_pos.weight.dtype == torch.float16
    assert gn_pos.weight.device.type == "cpu"

    # Duplicate positional + keyword, unexpected keyword, excess positional -> TypeError
    with pytest.raises(TypeError):
        nn.GroupNorm(2, 4, 1e-5, eps=1e-4)
    with pytest.raises(TypeError):
        nn.GroupNorm(2, 4, unknown_kw=True)
    with pytest.raises(TypeError):
        nn.GroupNorm(2, 4, 1e-5, True, "cpu", torch.float32, 999)

    # BatchNorm2d Torch positional device & dtype, plus unexpected sync/is_train rejection
    bn_pos_dt = nn.BatchNorm2d(4, 1e-5, 0.1, True, True, "cpu", torch.float16)
    assert bn_pos_dt.weight.dtype == torch.float16
    assert bn_pos_dt.running_mean.dtype == torch.float16
    assert not hasattr(bn_pos_dt, "sync")
    with pytest.raises(TypeError):
        nn.BatchNorm2d(4, sync=True)
    with pytest.raises(TypeError):
        nn.BatchNorm2d(4, 1e-5, eps=1e-4)
