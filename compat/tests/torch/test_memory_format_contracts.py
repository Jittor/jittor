"""Regression tests for torch.memory_format contracts across factories, contiguous, and resize."""

import jittor as jt
import pytest
import torch
from _helpers.common import device_flags_for, get_all_device_types


@pytest.fixture(params=get_all_device_types())
def device(request):
    with jt.flag_scope(**device_flags_for(request.param), backend_fallback="error"):
        yield request.param


def test_memory_format_class_has_no_enum_like_attributes():
    for name in (
        "contiguous_format",
        "preserve_format",
        "channels_last",
        "channels_last_3d",
        "legacy_contiguous_format",
    ):
        assert not hasattr(torch.memory_format, name)
        assert isinstance(getattr(torch, name), torch.memory_format)
    assert torch.legacy_contiguous_format is torch.contiguous_format


def test_random_like_factories_respect_and_validate_memory_format(device):
    x4 = torch.empty((2, 3, 4, 5), device=device)
    x4cl = torch.empty((2, 3, 4, 5), device=device, memory_format=torch.channels_last)
    x4t = x4.transpose(1, 2)
    x5cl = torch.empty((2, 3, 4, 5, 6), device=device, memory_format=torch.channels_last_3d)
    x2 = torch.arange(6.0, device=device).reshape(2, 3)

    for fn in (torch.rand_like, torch.randn_like):
        assert fn(x4cl).stride() == (60, 1, 15, 3)
        assert fn(x4cl, memory_format=None).stride() == (60, 1, 15, 3)
        assert fn(x4cl, memory_format=torch.preserve_format).stride() == (60, 1, 15, 3)
        assert fn(x4cl, memory_format=torch.contiguous_format).stride() == (60, 20, 5, 1)
        assert fn(x4, memory_format=torch.channels_last).stride() == (60, 1, 15, 3)
        assert fn(x4t, memory_format=torch.preserve_format).stride() == (60, 5, 20, 1)
        assert fn(x5cl).stride() == (360, 1, 90, 18, 3)
        with pytest.raises(RuntimeError, match="required rank 4 tensor to use channels_last format"):
            fn(x2, memory_format=torch.channels_last)
        with pytest.raises(
            TypeError,
            match=r"received an invalid combination of arguments - got \(Tensor, memory_format=str\)",
        ):
            fn(x4, memory_format="channels_last")

    assert torch.randint_like(x4cl, 10).stride() == (60, 1, 15, 3)
    assert torch.randint_like(x4, 10, memory_format=torch.channels_last).stride() == (60, 1, 15, 3)
    assert torch.randint_like(x4cl, 10, memory_format=torch.contiguous_format).stride() == (60, 20, 5, 1)
    assert torch.randint_like(x5cl, 10).stride() == (360, 1, 90, 18, 3)
    with pytest.raises(RuntimeError, match="required rank 4 tensor to use channels_last format"):
        torch.randint_like(x2, 10, memory_format=torch.channels_last)
    with pytest.raises(
        TypeError,
        match=r"randint_like\(\) received an invalid combination of arguments - got \(Tensor, int, memory_format=str\)",
    ):
        torch.randint_like(x4, 10, memory_format="channels_last")


def test_constant_like_and_empty_memory_format_validation(device):
    x4 = torch.empty((2, 3, 4, 5), device=device)

    for name, fn in (
        ("zeros_like", lambda mf: torch.zeros_like(x4, memory_format=mf)),
        ("ones_like", lambda mf: torch.ones_like(x4, memory_format=mf)),
        ("full_like", lambda mf: torch.full_like(x4, 1.0, memory_format=mf)),
        ("empty_like", lambda mf: torch.empty_like(x4, memory_format=mf)),
    ):
        for bad, bad_name in (("channels_last", "str"), (0, "int"), (True, "bool")):
            with pytest.raises(
                TypeError,
                match=rf"{name}\(\): argument 'memory_format' must be torch\.memory_format, not {bad_name}",
            ):
                fn(bad)

    with pytest.raises(RuntimeError, match=r"^unsupported memory format Preserve$"):
        torch.empty((2, 3), device=device, memory_format=torch.preserve_format)
    with pytest.raises(RuntimeError, match=r"^unsupported memory format Preserve$"):
        torch.empty((2, 3), device="meta", memory_format=torch.preserve_format)
    assert torch.empty((2, 3, 4, 5), device="meta", memory_format=torch.channels_last).stride() == (60, 1, 15, 3)
    with pytest.raises(RuntimeError, match="required rank 4 tensor to use channels_last format"):
        torch.empty((2, 3), device="meta", memory_format=torch.channels_last)
    for bad, bad_name in (("channels_last", "str"), (0, "int"), (True, "bool")):
        with pytest.raises(
            TypeError,
            match=rf"empty\(\) received an invalid combination of arguments - got \(tuple, memory_format={bad_name}\)",
        ):
            torch.empty((2, 3), memory_format=bad)
        with pytest.raises(
            TypeError,
            match=rf"empty\(\) received an invalid combination of arguments - got \(tuple, device=str, memory_format={bad_name}\)",
        ):
            torch.empty((2, 3), device="meta", memory_format=bad)


def test_contiguous_and_is_contiguous_memory_format_contracts(device):
    x4 = torch.empty((2, 3, 4, 5), device=device)
    x4cl = torch.empty((2, 3, 4, 5), device=device, memory_format=torch.channels_last)
    x4t = x4.transpose(1, 2)
    x2 = torch.arange(6.0, device=device).reshape(2, 3)

    c4 = x4.contiguous(memory_format=torch.preserve_format)
    assert c4 is x4 and c4.stride() == (60, 20, 5, 1)
    c2 = x2.contiguous(memory_format=torch.preserve_format)
    assert c2 is x2 and c2.stride() == (3, 1)

    for non_contig in (x4cl, x4t):
        with pytest.raises(
            RuntimeError,
            match="preserve memory format is unsupported by the contiguous operator",
        ):
            non_contig.contiguous(memory_format=torch.preserve_format)

    for bad, bad_name in (
        (None, "NoneType"),
        ("channels_last", "str"),
        ("contiguous_format", "str"),
        (0, "int"),
        (True, "bool"),
    ):
        with pytest.raises(
            TypeError,
            match=rf"contiguous\(\): argument 'memory_format' must be torch\.memory_format, not {bad_name}",
        ):
            x4.contiguous(memory_format=bad)
        with pytest.raises(
            TypeError,
            match=rf"is_contiguous\(\): argument 'memory_format' must be torch\.memory_format, not {bad_name}",
        ):
            x4.is_contiguous(memory_format=bad)
    with pytest.raises(TypeError, match=r"contiguous\(\): argument 'memory_format' must be torch\.memory_format, not NoneType"):
        x4t.contiguous(memory_format=None)
    with pytest.raises(TypeError, match=r"is_contiguous\(\): argument 'memory_format' must be torch\.memory_format, not NoneType"):
        x4t.is_contiguous(memory_format=None)


def test_resize_and_resize_as_memory_format_contracts(device):
    x4 = torch.empty((2, 3, 4, 5), device=device)
    x4cl = torch.empty((2, 3, 4, 5), device=device, memory_format=torch.channels_last)
    x4t = x4.transpose(1, 2)
    x5 = torch.empty((2, 3, 4, 5, 6), device=device)
    x5cl = torch.empty((2, 3, 4, 5, 6), device=device, memory_format=torch.channels_last_3d)

    assert x4cl.clone().resize_((2, 3, 4, 5), memory_format=torch.contiguous_format).stride() == (60, 20, 5, 1)
    assert x4cl.clone().resize_((2, 3, 4, 5), memory_format=None).stride() == (60, 1, 15, 3)
    assert x4cl.clone().resize_as_(x4cl, memory_format=torch.contiguous_format).stride() == (60, 20, 5, 1)
    assert x4cl.clone().resize_as_(x4cl, memory_format=None).stride() == (60, 1, 15, 3)
    assert x4.clone().resize_as_(x4cl, memory_format=None).stride() == (60, 20, 5, 1)
    assert x4.clone().resize_as_(x4cl, memory_format=torch.preserve_format).stride() == (60, 1, 15, 3)
    assert x5.clone().resize_as_(x5cl, memory_format=torch.preserve_format).stride() == (360, 1, 90, 18, 3)
    assert x4.clone().resize_as_(x4t, memory_format=torch.preserve_format).stride() == (60, 15, 5, 1)

    with pytest.raises(RuntimeError, match=r"^Unsupported memory formatPreserve$"):
        torch.empty((2, 3), device=device).resize_((2, 3, 4, 5), memory_format=torch.preserve_format)

    for bad, bad_name in (("channels_last", "str"), ("contiguous_format", "str"), (0, "int"), (True, "bool")):
        with pytest.raises(
            TypeError,
            match=rf"resize_\(\): argument 'memory_format' must be torch\.memory_format, not {bad_name}",
        ):
            torch.empty((2, 3), device=device).resize_((2, 3, 4, 5), memory_format=bad)
        with pytest.raises(
            TypeError,
            match=rf"resize_as_\(\): argument 'memory_format' must be torch\.memory_format, not {bad_name}",
        ):
            torch.empty((2, 3), device=device).resize_as_(x4cl, memory_format=bad)


def test_resize_as_preserve_format_ambiguous_singleton_and_zero_shapes(device):
    for shp, exp_c, exp_cl in (
        ((2, 1, 4, 5), (20, 20, 5, 1), (20, 1, 5, 1)),
        ((2, 3, 1, 1), (3, 1, 1, 1), (3, 1, 3, 3)),
        ((1, 1, 1, 1), (1, 1, 1, 1), (1, 1, 1, 1)),
        ((0, 3, 4, 5), (60, 20, 5, 1), (60, 20, 5, 1)),
    ):
        t_c = torch.empty(shp, device=device)
        t_cl = torch.empty(shp, device=device, memory_format=torch.channels_last)
        assert torch.empty((1,), device=device).resize_as_(t_c, memory_format=torch.preserve_format).stride() == exp_c
        assert torch.empty((1,), device=device).resize_as_(t_cl, memory_format=torch.preserve_format).stride() == exp_cl
        # Same-shape layout conversion must also update ambiguous singleton strides.
        if 0 not in shp and shp != (1, 1, 1, 1):
            assert t_c.clone().resize_as_(t_cl, memory_format=torch.preserve_format).stride() == exp_cl
            assert t_cl.clone().resize_as_(t_c, memory_format=torch.preserve_format).stride() == exp_c

    for shp, exp_c, exp_cl in (
        ((2, 1, 2, 3, 4), (24, 24, 12, 4, 1), (24, 1, 12, 4, 1)),
        ((2, 3, 1, 1, 1), (3, 1, 1, 1, 1), (3, 1, 3, 3, 3)),
        ((0, 3, 2, 3, 4), (72, 24, 12, 4, 1), (72, 24, 12, 4, 1)),
    ):
        t_c = torch.empty(shp, device=device)
        t_cl = torch.empty(shp, device=device, memory_format=torch.channels_last_3d)
        assert torch.empty((1,), device=device).resize_as_(t_c, memory_format=torch.preserve_format).stride() == exp_c
        assert torch.empty((1,), device=device).resize_as_(t_cl, memory_format=torch.preserve_format).stride() == exp_cl
