"""Regression tests for ``torch.autograd`` anomaly detection contracts."""

import inspect
import warnings

import pytest
import torch


_DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


def test_anomaly_public_surface_signatures_and_state_transitions():
    assert hasattr(torch, "is_anomaly_enabled")
    assert hasattr(torch, "is_anomaly_check_nan_enabled")
    assert hasattr(torch, "set_anomaly_enabled")
    assert inspect.isclass(torch.autograd.detect_anomaly)
    assert inspect.isclass(torch.autograd.set_detect_anomaly)
    assert str(inspect.signature(torch.autograd.detect_anomaly)) == "(check_nan=True) -> None"
    assert str(inspect.signature(torch.autograd.set_detect_anomaly)) == "(mode: bool, check_nan: bool = True) -> None"

    assert torch.is_anomaly_enabled() is False
    assert torch.is_anomaly_check_nan_enabled() is True

    # Argument validation
    with pytest.raises(TypeError, match=r"argument 'enabled' \(position 1\) must be bool, not str"):
        torch.autograd.set_detect_anomaly("yes")
    with pytest.raises(TypeError, match=r"argument 'enabled' \(position 1\) must be bool, not int"):
        torch.autograd.set_detect_anomaly(1)
    with pytest.raises(TypeError, match=r"argument 'check_nan' \(position 2\) must be bool, not int"):
        torch.set_anomaly_enabled(True, 1)
    with pytest.raises(TypeError, match=r"missing 1 required positional argument: 'mode'"):
        torch.autograd.set_detect_anomaly()
    with pytest.raises(TypeError, match=r"unexpected keyword argument 'bogus'"):
        torch.autograd.set_detect_anomaly(True, bogus=1)
    with pytest.raises(TypeError, match=r"unexpected keyword argument 'bogus'"):
        torch.autograd.detect_anomaly(bogus=1)

    # Warnings: detect_anomaly warns on construction, set_detect_anomaly does not.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.autograd.detect_anomaly()
    assert len(caught) == 1
    assert "Anomaly Detection has been enabled" in str(caught[0].message)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            torch.autograd.set_detect_anomaly(True)
            assert torch.is_anomaly_enabled() is True
            assert torch.is_anomaly_check_nan_enabled() is True
            with torch.autograd.set_detect_anomaly(False):
                assert torch.is_anomaly_enabled() is False
            assert torch.is_anomaly_enabled() is True
        finally:
            torch.autograd.set_detect_anomaly(False)
    assert len(caught) == 0
    assert torch.is_anomaly_enabled() is False

    # Context restoration including check_nan=False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with torch.autograd.detect_anomaly(check_nan=False):
            assert (torch.is_anomaly_enabled(), torch.is_anomaly_check_nan_enabled()) == (True, False)
    assert (torch.is_anomaly_enabled(), torch.is_anomaly_check_nan_enabled()) == (False, True)

    try:
        torch.set_anomaly_enabled(True, False)
        assert (torch.is_anomaly_enabled(), torch.is_anomaly_check_nan_enabled()) == (True, False)
    finally:
        torch.set_anomaly_enabled(False)
    assert (torch.is_anomaly_enabled(), torch.is_anomaly_check_nan_enabled()) == (False, True)


class _NanBwdFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x * 2.0

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output * float("nan")


class _NanFwdFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x * float("nan")

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output * 2.0


@pytest.mark.parametrize("device", _DEVICES)
def test_anomaly_backward_nan_detection_and_controls(device):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        # detect_anomaly context manager catches op backward NaN
        with pytest.raises(RuntimeError, match=r"Function 'MulBackward0' returned nan values in its 0th output\."):
            with torch.autograd.detect_anomaly():
                x = torch.tensor([1.0, 2.0], device=device, requires_grad=True)
                y = x * torch.tensor(float("nan"), device=device)
                y.sum().backward()

        # Global set_detect_anomaly catches op backward NaN
        torch.autograd.set_detect_anomaly(True)
        try:
            with pytest.raises(RuntimeError, match=r"Function 'MulBackward0' returned nan values in its 0th output\."):
                x = torch.tensor([1.0, 2.0], device=device, requires_grad=True)
                y = x * torch.tensor(float("nan"), device=device)
                y.sum().backward()

            # Second input slot reports 1th output
            with pytest.raises(RuntimeError, match=r"Function 'MulBackward0' returned nan values in its 1th output\."):
                a = torch.tensor([float("nan"), 2.0], device=device, requires_grad=False)
                b = torch.tensor([1.0, 2.0], device=device, requires_grad=True)
                (a * b).sum().backward()
        finally:
            torch.autograd.set_detect_anomaly(False)

        # Custom autograd.Function backward NaN
        with pytest.raises(RuntimeError, match=r"Function '_NanBwdFnBackward' returned nan values in its 0th output\."):
            with torch.autograd.detect_anomaly():
                x = torch.tensor([1.0, 2.0], device=device, requires_grad=True)
                _NanBwdFn.apply(x).sum().backward()

        # torch.autograd.grad NaN
        with pytest.raises(RuntimeError, match=r"Function 'MulBackward0' returned nan values in its 0th output\."):
            with torch.autograd.detect_anomaly():
                x = torch.tensor([1.0, 2.0], device=device, requires_grad=True)
                y = x * torch.tensor(float("nan"), device=device)
                torch.autograd.grad(y.sum(), x)

        # Controls: check_nan=False allows NaN; forward NaN with finite backward passes; inf passes.
        with torch.autograd.detect_anomaly(check_nan=False):
            x = torch.tensor([1.0, 2.0], device=device, requires_grad=True)
            (x * torch.tensor(float("nan"), device=device)).sum().backward()
            assert torch.isnan(x.grad).all().item()

        with torch.autograd.detect_anomaly():
            x = torch.tensor([1.0, 2.0], device=device, requires_grad=True)
            _NanFwdFn.apply(x).sum().backward()
            assert x.grad.detach().cpu().tolist() == [2.0, 2.0]

        with torch.autograd.detect_anomaly():
            x = torch.tensor([1.0, 2.0], device=device, requires_grad=True)
            torch.exp(x * 1000.0).sum().backward()
            assert torch.isinf(x.grad).all().item()


def test_anomaly_context_reuse_reentrancy_and_thread_isolation():
    import threading
    from jittor.compat.torch import _anomaly_mode

    assert _anomaly_mode._ACTIVE_CHECK_THREADS == 0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Context reuse and reentrancy snapshot state at __enter__, not __init__.
        cm = torch.autograd.detect_anomaly()
        assert torch.is_anomaly_enabled() is False
        with cm:
            assert torch.is_anomaly_enabled() is True
            with cm:
                assert torch.is_anomaly_enabled() is True
            assert torch.is_anomaly_enabled() is True
        assert torch.is_anomaly_enabled() is False
        # Re-entering after an external state change restores the state at __enter__.
        torch.autograd.set_detect_anomaly(True, check_nan=False)
        try:
            with cm:
                assert (torch.is_anomaly_enabled(), torch.is_anomaly_check_nan_enabled()) == (True, True)
            assert (torch.is_anomaly_enabled(), torch.is_anomaly_check_nan_enabled()) == (True, False)
        finally:
            torch.autograd.set_detect_anomaly(False)
        assert (torch.is_anomaly_enabled(), torch.is_anomaly_check_nan_enabled()) == (False, True)

        # Two threads entering/exiting concurrently must stay isolated and never leak active count.
        barrier_enter = threading.Barrier(2)
        barrier_exit_t1 = threading.Barrier(2)
        errors = []
        observed = {}

        def worker_a():
            try:
                with torch.autograd.detect_anomaly():
                    barrier_enter.wait(timeout=5)
                    observed["a_inside"] = torch.is_anomaly_enabled()
                barrier_exit_t1.wait(timeout=5)
                observed["a_after"] = torch.is_anomaly_enabled()
            except Exception as exc:
                errors.append(exc)

        def worker_b():
            try:
                barrier_enter.wait(timeout=5)
                observed["b_while_a_active"] = torch.is_anomaly_enabled()
                with torch.autograd.detect_anomaly():
                    observed["b_inside"] = torch.is_anomaly_enabled()
                    barrier_exit_t1.wait(timeout=5)
                    observed["b_still_inside_after_a_exit"] = torch.is_anomaly_enabled()
                observed["b_after"] = torch.is_anomaly_enabled()
            except Exception as exc:
                errors.append(exc)

        t1 = threading.Thread(target=worker_a)
        t2 = threading.Thread(target=worker_b)
        t1.start()
        t2.start()
        t1.join(timeout=10)
        t2.join(timeout=10)

    assert not errors, errors
    assert observed == {
        "a_inside": True,
        "a_after": False,
        "b_while_a_active": False,
        "b_inside": True,
        "b_still_inside_after_a_exit": True,
        "b_after": False,
    }
    assert torch.is_anomaly_enabled() is False
    assert _anomaly_mode._ACTIVE_CHECK_THREADS == 0

