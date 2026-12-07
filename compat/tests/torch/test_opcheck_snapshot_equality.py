"""Schema snapshots retain tolerance callbacks for actual value differences.

Run these against Native Torch as well. Native may call the FP8 helper for
unchanged snapshots; the shim avoids that unnecessary FP64 conversion without
claiming general accelerator FP64 support.
"""
import uuid

import pytest
import torch


@pytest.fixture
def make_op():
    libraries = []

    def create(schema, kernel):
        namespace = "schema_snapshot_" + uuid.uuid4().hex
        library = torch.library.Library(namespace, "DEF")
        libraries.append(library)
        library.define(schema)
        library.impl("f", kernel, "CPU")
        return getattr(torch.ops, namespace).f.default

    return create


def check(op, sample):
    return torch.library.opcheck(op, (sample,), test_utils="test_schema")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("values", [[1., -2., 0., -0.],
                                    [float("inf"), -float("inf")],
                                    [float("nan"), 0., -0.]])
def test_unchanged_snapshot_avoids_unnecessary_fp64_helper(make_op, monkeypatch, dtype, values):
    calls = []

    def fp8_allclose(a, b, rtol=1e-5, atol=1e-8, equal_nan=False):
        calls.append((a.dtype, b.dtype))
        # Same conversion as the official vLLM FP8 comparison helper. CPU
        # executes it on Native; ACL would reject this unnecessary FP64 Cast.
        return bool(torch.all(torch.isclose(a.double(), b.double(), rtol=rtol,
                                            atol=atol, equal_nan=equal_nan)).item())

    op = make_op("f(Tensor x) -> ()", lambda x: None)
    sample = torch.tensor(values, dtype=dtype, device="cpu")
    with monkeypatch.context() as patch:
        patch.setattr(torch, "allclose", fp8_allclose)
        assert check(op, sample) == {"test_schema": "SUCCESS"}
    if hasattr(torch.Tensor, "_storage_address"):
        assert calls == []
    else:
        assert calls  # Native counterpart exercises the actual helper.
    torch.testing.assert_close(sample, torch.tensor(values, dtype=dtype, device="cpu"),
                               rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("delta,accepted", [(5e-6, True), (5e-4, False)])
def test_actual_difference_preserves_original_tolerance_callback(make_op, monkeypatch, delta, accepted):
    calls = []
    original = torch.allclose

    def recorded_allclose(a, b, rtol=1e-5, atol=1e-8, equal_nan=False):
        calls.append({"rtol": rtol, "atol": atol, "equal_nan": equal_nan})
        return original(a, b, rtol=rtol, atol=atol, equal_nan=equal_nan)

    def kernel(x):
        x.copy_(x + delta)

    op = make_op("f(Tensor x) -> ()", kernel)
    sample = torch.ones(2, dtype=torch.float32, device="cpu")
    with monkeypatch.context() as patch:
        patch.setattr(torch, "allclose", recorded_allclose)
        if accepted:
            assert check(op, sample) == {"test_schema": "SUCCESS"}
        else:
            with pytest.raises(Exception, match="not defined as mutable"):
                check(op, sample)
    assert calls and all(call == {"rtol": 1e-5, "atol": 1e-8, "equal_nan": True}
                         for call in calls)
    torch.testing.assert_close(sample, torch.ones_like(sample), rtol=0, atol=0)


@pytest.mark.parametrize("before,after", [(float("inf"), -float("inf")),
                                         (1., float("inf")),
                                         (float("nan"), 1.),
                                         (1., float("nan"))])
def test_unequal_nonfinite_values_reach_comparison_callback(make_op, monkeypatch, before, after):
    calls = []

    def reject_difference(a, b, **kwargs):
        calls.append(kwargs)
        return False

    def kernel(x):
        x.fill_(after)

    op = make_op("f(Tensor x) -> ()", kernel)
    with monkeypatch.context() as patch:
        patch.setattr(torch, "allclose", reject_difference)
        with pytest.raises(Exception, match="not defined as mutable"):
            check(op, torch.tensor([before], dtype=torch.float32, device="cpu"))
    assert calls  # The fast path must not accept mismatched Inf/NaN values.


def test_signed_zero_change_keeps_native_allclose_meaning(make_op):
    def kernel(x):
        x.copy_(-x)

    op = make_op("f(Tensor x) -> ()", kernel)
    sample = torch.tensor([0., -0.], dtype=torch.float32, device="cpu")
    assert check(op, sample) == {"test_schema": "SUCCESS"}


def test_equal_values_do_not_hide_storage_replacement(make_op):
    def kernel(x):
        x.set_(torch.ones_like(x))

    op = make_op("f(Tensor x) -> ()", kernel)
    with pytest.raises(Exception, match="not defined as mutable"):
        check(op, torch.ones(2, device="cpu"))


@pytest.mark.parametrize("alias_kind", ["input", "outputs"])
def test_equal_snapshots_do_not_hide_undeclared_aliases(make_op, alias_kind):
    if alias_kind == "input":
        op = make_op("f(Tensor x) -> Tensor", lambda x: x.detach())
    else:
        def kernel(x):
            output = x + 1
            return output, output.detach()
        op = make_op("f(Tensor x) -> (Tensor, Tensor)", kernel)
    with pytest.raises(Exception, match="alias"):
        check(op, torch.ones(2, device="cpu"))
