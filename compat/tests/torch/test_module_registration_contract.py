"""Regression tests for PyTorch nn.Module registration/overwrite error contract (#19116)."""
import pytest
import torch
import torch.nn as nn


def _fresh(device):
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.ones(2, device=device))
            self.register_buffer("b", torch.zeros(2, device=device))
            self.sub = nn.ReLU()
            self.plain = 42

    return M()


@pytest.mark.parametrize(
    "device",
    ["cpu"] + (["cuda"] if torch.cuda.is_available() else []),
)
def test_module_registration_and_overwrite_error_contract(device):
    m = _fresh(device)
    with pytest.raises(KeyError, match="already exists"):
        m.register_buffer("p", torch.zeros(2, device=device))
    assert isinstance(m.p, nn.Parameter)

    with pytest.raises(KeyError, match="already exists"):
        m.register_buffer("plain", torch.zeros(2, device=device))
    assert m.plain == 42 and "plain" not in m.state_dict()

    with pytest.raises(KeyError, match="already exists"):
        m.register_parameter("b", nn.Parameter(torch.ones(2, device=device)))
    assert "b" in dict(m.named_buffers()) and "b" not in dict(m.named_parameters())

    with pytest.raises(KeyError, match="already exists"):
        m.add_module("p", nn.ReLU())
    assert isinstance(m.p, nn.Parameter)
    assert "p" in dict(m.named_parameters())

    with pytest.raises(KeyError, match="already exists"):
        m.add_module("plain", nn.ReLU())
    assert m.plain == 42

    with pytest.raises(TypeError, match="as parameter 'p'"):
        m.p = torch.full((2,), 7.0, device=device)
    assert isinstance(m.p, nn.Parameter)
    assert m.p.requires_grad

    with pytest.raises(TypeError, match="as parameter 'p'"):
        m.p = 123

    with pytest.raises(TypeError, match="as child module 'sub'"):
        m.sub = torch.ones(2, device=device)

    with pytest.raises(TypeError, match="as buffer 'b'"):
        m.b = 123

    # Invalid names in add_module / register_buffer / register_parameter
    q = nn.Module()
    for bad in ("x.y", ""):
        with pytest.raises(KeyError):
            q.add_module(bad, nn.ReLU())
        with pytest.raises(KeyError):
            q.register_buffer(bad, torch.zeros(2, device=device))
        with pytest.raises(KeyError):
            q.register_parameter(bad, nn.Parameter(torch.ones(2, device=device)))
    assert list(q._modules.keys()) == []
    assert list(q._buffers.keys()) == []
    assert list(q._parameters.keys()) == []

    # Same-category overwrite and None assignment remain allowed.
    m.register_buffer("b", torch.ones(2, device=device) * 3.0)
    assert m.b.cpu().tolist() == [3.0, 3.0]
    m.b = torch.ones(2, device=device) * 4.0
    assert m.b.cpu().tolist() == [4.0, 4.0]
    m.register_parameter("p", nn.Parameter(torch.ones(2, device=device) * 5.0))
    assert m.p.cpu().tolist() == [5.0, 5.0]
    m.add_module("sub", nn.Identity())
    assert isinstance(m.sub, nn.Identity)
    m.p = None
    assert m.p is None
    m.b = None
    assert m.b is None
    m.sub = None
    assert m.sub is None
