"""Tests for torch.nn.Sequential named attribute replacement and deletion."""

from collections import OrderedDict

import numpy as np
import pytest
import torch
import torch.nn as nn


def test_torch_sequential_named_setattr_and_delattr():
    fc1 = nn.Linear(2, 2, bias=False)
    fc2 = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        fc1.weight.fill_(1.0)
        fc2.weight.fill_(2.0)
    seq = nn.Sequential(OrderedDict([("fc1", fc1), ("act", nn.ReLU()), ("fc2", fc2)]))

    new_fc1 = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        new_fc1.weight.fill_(3.0)
    setattr(seq, "fc1", new_fc1)

    assert seq.fc1 is new_fc1
    assert seq[0] is new_fc1
    assert dict(seq.named_children())["fc1"] is new_fc1
    assert list(seq._modules.keys()) == ["fc1", "act", "fc2"]
    assert set(seq.state_dict().keys()) == {"fc1.weight", "fc2.weight"}

    x = torch.tensor([[1.0, 1.0]], requires_grad=True)
    y = seq(x)
    y.sum().backward()
    # fc1: [6, 6] -> ReLU -> fc2 (weight=2): [24, 24]
    np.testing.assert_allclose(y.detach().numpy(), [[24.0, 24.0]], rtol=1e-5, atol=1e-5)
    assert fc1.weight.grad is None
    assert new_fc1.weight.grad is not None

    with pytest.raises(TypeError, match="as child module 'fc1'"):
        seq.fc1 = 123
    with pytest.raises(TypeError, match="as child module 'fc1'"):
        seq.fc1 = lambda t: t

    # Module registration hook must fire when replacing an existing Sequential child.
    hook_calls = []
    hook_replacement = nn.Linear(2, 2, bias=False)
    handle = torch.nn.modules.module.register_module_module_registration_hook(
        lambda mod, name, child: (
            hook_calls.append((mod, name, child)) or (hook_replacement if name == "fc1" else None)
        )
    )
    try:
        candidate = nn.Linear(2, 2, bias=False)
        seq.fc1 = candidate
        assert hook_calls == [(seq, "fc1", candidate)]
        assert seq.fc1 is hook_replacement
        assert seq._modules["fc1"] is hook_replacement
    finally:
        handle.remove()

    del seq.fc1
    assert list(seq._modules.keys()) == ["act", "fc2"]
    assert not hasattr(seq, "fc1")
    assert set(seq.state_dict().keys()) == {"fc2.weight"}

    with pytest.raises(AttributeError):
        delattr(seq, "missing")


def test_torch_sequential_numeric_delattr_and_descriptor_subclass():
    s = nn.Sequential(nn.Linear(2, 2, bias=False), nn.ReLU())
    with pytest.raises(TypeError):
        setattr(s, "0", 123)
    delattr(s, "0")
    assert list(s._modules.keys()) == ["1"]

    class AttrSeq(nn.Sequential):
        @property
        def layers(self):
            return self._store

        @layers.setter
        def layers(self, value):
            self._store = value

    aseq = AttrSeq(OrderedDict([("a", nn.Identity()), ("b", nn.ReLU())]))
    rep = nn.Identity()
    aseq.a = rep
    assert aseq.a is rep
    assert aseq._modules["a"] is rep
    del aseq.a
    assert list(aseq._modules.keys()) == ["b"]

    class PropSeq(nn.Sequential):
        @property
        def layers(self):
            return self.__dict__["_backing_layers"]

        @layers.setter
        def layers(self, value):
            self.__dict__["_backing_layers"] = value

    ps = PropSeq(OrderedDict([("a", nn.Identity()), ("b", nn.ReLU())]))
    rep2 = nn.Identity()
    ps.a = rep2
    assert ps.a is rep2
    assert ps._modules["a"] is rep2
    del ps.a
    assert list(ps._modules.keys()) == ["b"]

    # A child literally named "layers" is replaced and deleted safely without destroying storage,
    # and reassigning seq.layers keeps vars(seq)["_modules"] synchronized.
    import collections

    lseq = nn.Sequential(OrderedDict([("layers", nn.Linear(2, 2, bias=False))]))
    rep_layers = nn.Identity()
    lseq.layers = rep_layers
    assert len(lseq) == 1
    assert lseq._modules["layers"] is rep_layers
    with pytest.raises(TypeError, match="as child module 'layers'"):
        lseq.layers = 123
    lseq.layers = collections.UserDict(lseq.layers)
    assert vars(lseq)["_modules"] is lseq.layers
    del lseq.layers
    assert len(lseq) == 0
    assert "layers" not in lseq._modules
    assert "layers" not in vars(lseq)["_modules"]
    with pytest.raises(AttributeError):
        del lseq.layers
    assert len(lseq) == 0

    # Even a compat subclass with a @layers.deleter fails atomically on second del seq.layers.
    class DelLayersSeq(nn.Sequential):
        @property
        def layers(self):
            return self.__dict__["_backing"]

        @layers.setter
        def layers(self, value):
            self.__dict__["_backing"] = value

        @layers.deleter
        def layers(self):
            del self.__dict__["_backing"]

    dseq = DelLayersSeq(OrderedDict([("layers", nn.Identity())]))
    del dseq.layers
    assert len(dseq) == 0
    with pytest.raises(AttributeError):
        del dseq.layers
    assert len(dseq) == 0

    # Reassigning backing store on AttrSeq (without a "_store" child) or assigning _modules on a
    # copying-setter subclass keeps vars(seq)["_modules"] synchronized with seq.layers.
    sync_aseq = AttrSeq(OrderedDict([("layers", nn.Identity())]))
    sync_aseq._store = collections.UserDict(sync_aseq.layers)
    assert vars(sync_aseq)["_modules"] is sync_aseq.layers
    del sync_aseq.layers
    assert "layers" not in vars(sync_aseq)["_modules"]

    class CopyLayersSeq(nn.Sequential):
        @property
        def layers(self):
            return self._store

        @layers.setter
        def layers(self, value):
            self._store = OrderedDict(value)

    cseq = CopyLayersSeq(OrderedDict([("layers", nn.Identity())]))
    cseq._modules = collections.UserDict(cseq.layers)
    assert vars(cseq)["_modules"] is cseq.layers
    del cseq.layers
    assert "layers" not in vars(cseq)["_modules"]

    # Replacing children named like internal data descriptors updates the child, not internal state,
    # while mapping writes to _parameters/_modules/_forward_hooks still reach their setters.
    mseq = nn.Sequential(OrderedDict([("_modules", nn.Linear(2, 2, bias=False))]))
    rep_mod = nn.Identity()
    mseq._modules = rep_mod
    assert len(mseq) == 1
    assert mseq._modules["_modules"] is rep_mod
    with pytest.raises(TypeError, match="as child module '_modules'"):
        mseq._modules = 123

    pseq = nn.Sequential(OrderedDict([("_parameters", nn.Linear(2, 2, bias=False))]))
    custom_params = OrderedDict()
    pseq._parameters = custom_params
    assert pseq._parameters is custom_params
    rep_p = nn.Identity()
    pseq._parameters = rep_p
    assert pseq._modules["_parameters"] is rep_p
    assert pseq._parameters is custom_params
    with pytest.raises(TypeError, match="as child module '_parameters'"):
        pseq._parameters = 123

    fhseq = nn.Sequential(OrderedDict([("_forward_hooks", nn.Linear(2, 2, bias=False))]))
    fh_hits = []
    fhseq.register_forward_hook(lambda mod, inp, out: fh_hits.append(1))
    rep_fh = nn.Identity()
    fhseq._forward_hooks = rep_fh
    assert fhseq._modules["_forward_hooks"] is rep_fh
    assert fhseq._has_hooks()
    fhseq(torch.ones(2))
    assert fh_hits == [1]

    # Deleting children named like internal hook/checkpoint attributes keeps hooks active.
    sd_hits = []
    pre_hits = []
    post_hits = []
    fhseq.register_state_dict_post_hook(lambda mod, sd, prefix, local_meta: sd_hits.append(prefix))
    fhseq.register_load_state_dict_pre_hook(
        lambda mod, sd, prefix, local_meta, strict, missing, unexpected, err: pre_hits.append(prefix)
    )
    fhseq.register_load_state_dict_post_hook(lambda mod, incompatible: post_hits.append(1))
    for internal_name in (
        "_hook_table_created",
        "_state_dict_hooks",
        "_load_state_dict_pre_hooks",
        "_load_state_dict_post_hooks",
        "_state_dict_hook_options",
    ):
        fhseq.add_module(internal_name, nn.Identity())
        delattr(fhseq, internal_name)
        assert internal_name not in fhseq._modules
    assert fhseq._has_hooks()
    fhseq(torch.ones(2))
    assert fh_hits == [1, 1]
    sd = fhseq.state_dict()
    assert len(sd_hits) == 1
    fhseq.load_state_dict(sd)
    assert len(pre_hits) == 1
    assert len(post_hits) == 1

    # Training flags on descriptor-backed Sequential with child "is_train"/"training":
    # bool updates training mode, Module replaces the child without corrupting training flag.
    taseq = AttrSeq(OrderedDict([("is_train", nn.Identity()), ("training", nn.ReLU())]))
    taseq.eval()
    assert not taseq.training
    rep_tr = nn.Identity()
    taseq.training = rep_tr
    assert taseq._modules["training"] is rep_tr
    assert taseq.training is False
    taseq.is_train = True
    assert taseq.training is True
    taseq.training = False
    assert taseq.training is False
    assert isinstance(taseq._modules["is_train"], nn.Identity)
    assert taseq._modules["training"] is rep_tr
    with pytest.raises(TypeError, match="as child module 'training'"):
        taseq.training = 123
    with pytest.raises(TypeError, match="as child module 'is_train'"):
        taseq.is_train = 123

    # Deleting a read-only descriptor fails atomically without removing same-named child.
    hseq = nn.Sequential(OrderedDict([("_forward_hooks", nn.Identity())]))
    with pytest.raises(AttributeError):
        del hseq._forward_hooks
    assert "_forward_hooks" in hseq._modules

    # Non-persistent buffer shadowed by a child clears buffer metadata on delattr.
    bseq = nn.Sequential(OrderedDict([("fc", nn.Identity())]))
    bseq.register_buffer("foo", torch.ones(2), persistent=False)
    bseq.add_module("foo", nn.ReLU())
    del bseq.foo
    bseq.foo = nn.Parameter(torch.ones(2))
    assert "foo" in bseq.state_dict()


def test_torch_sequential_shadowed_attr_descriptor_and_param_delattr():
    # Shadowed attribute cleared when child is added / replaced.
    seq = nn.Sequential()
    seq.foo = nn.Linear(2, 2, bias=False)
    second = nn.Identity()
    third = nn.ReLU()
    seq.add_module("foo", second)
    assert seq.foo is second
    assert "foo" not in seq.__dict__
    seq.foo = third
    assert seq.foo is third
    del seq.foo
    assert not hasattr(seq, "foo")

    # Data descriptor `layers` takes precedence over cached __dict__["layers"].
    class PropSeq(nn.Sequential):
        @property
        def layers(self):
            return self._real

        @layers.setter
        def layers(self, value):
            self._real = value

    pseq = PropSeq(OrderedDict([("a", nn.Identity())]))
    pseq.__dict__["layers"] = OrderedDict([("a", nn.ReLU())])
    rep = nn.Linear(2, 2, bias=False)
    pseq.a = rep
    assert pseq.a is rep
    assert pseq._real["a"] is rep

    # Deleting a standalone nn.Parameter clears `_parameter_names` so a subsequent
    # plain tensor assignment is not misclassified as a parameter.
    qseq = nn.Sequential(OrderedDict([("a", nn.Identity())]))
    qseq.p = nn.Parameter(torch.ones(2))
    assert "p" in dict(qseq.named_parameters())
    del qseq.p
    assert "p" not in qseq.__dict__.get("_parameter_names", ())
    qseq.p = torch.ones(2)
    assert "p" not in dict(qseq.named_parameters())

    # Underscore-prefixed user attribute & buffer cleared consistently on add_module/replace.
    p_seq = nn.Sequential()
    p_seq._head = nn.Linear(2, 2, bias=False)
    h2, h3 = nn.Identity(), nn.ReLU()
    p_seq.add_module("_head", h2)
    assert p_seq._head is h2
    p_seq._head = h3
    assert p_seq._head is h3
    del p_seq._head
    assert not hasattr(p_seq, "_head")

    p_seq.register_buffer("_mask", torch.ones(2), persistent=False)
    m_child = nn.Identity()
    p_seq.add_module("_mask", m_child)
    assert p_seq._mask is m_child
    assert "_mask" not in p_seq.__dict__.get("_buffer_names", ())

    # Atomicity: failed mapping write does not discard existing buffer registration.
    import collections as _collections

    class RejectFoo(_collections.UserDict):
        def __setitem__(self, k, v):
            if k == "foo":
                raise RuntimeError("reject foo")
            super().__setitem__(k, v)

    aseq = nn.Sequential()
    aseq.layers = RejectFoo()
    orig_buf = torch.ones(2)
    aseq.register_buffer("foo", orig_buf, persistent=False)
    with pytest.raises(RuntimeError, match="reject foo"):
        aseq.add_module("foo", nn.Identity())
    assert aseq.foo is orig_buf
    assert "foo" in aseq.__dict__.get("_buffer_names", ())


def test_torch_sequential_and_modulelist_setattr_registers_new_named_child():
    # Regression for #19106.
    for cls in (nn.Sequential, nn.ModuleList):
        c = cls([nn.Linear(2, 2, bias=False)])
        extra = nn.Linear(2, 2, bias=False)
        c.extra = extra
        assert c.extra is extra
        assert "extra" in c._modules and c._modules["extra"] is extra
        assert dict(c.named_children())["extra"] is extra
        assert "extra.weight" in c.state_dict()
        assert len(list(c.parameters())) == 2

        priv = nn.ReLU()
        c._priv = priv
        assert "_priv" in c._modules and c._modules["_priv"] is priv

        # Assigning None to a brand-new attribute does NOT register a child module.
        c.fresh_none = None
        assert "fresh_none" not in c._modules
        assert c.fresh_none is None

    # Module registration hook fires on new named child assignment too.
    seen = []
    replaced = nn.Identity()
    handle = torch.nn.modules.module.register_module_module_registration_hook(
        lambda mod, name, child: seen.append((mod, name, child)) or (replaced if name == "hooked" else None)
    )
    try:
        relu = nn.ReLU()
        seq = nn.Sequential(relu)
        orig = nn.Linear(2, 2)
        seq.hooked = orig
        assert seen == [(seq, "0", relu), (seq, "hooked", orig)]
        assert seq.hooked is replaced
        assert seq._modules["hooked"] is replaced
    finally:
        handle.remove()
