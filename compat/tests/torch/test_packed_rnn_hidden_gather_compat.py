"""Unsorted packed recurrence must keep the Torch frontend and device."""

import numpy as np
import pytest

import jittor as jt
import torch
from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence

from _helpers.common import device_flags_for, get_all_device_types
from jittor._runtime.fallback import forbid_backend_fallbacks


def _parts(state):
    return state if isinstance(state, tuple) else (state,)


def _permute(state, order):
    indices = torch.tensor(order, dtype=torch.int64, device=_parts(state)[0].device)
    values = tuple(torch.index_select(h, 1, indices) for h in _parts(state))
    return values if isinstance(state, tuple) else values[0]


@pytest.mark.parametrize("device", [d for d in get_all_device_types() if d in ("cpu", "cuda")])
@pytest.mark.parametrize("kind", ["LSTM", "GRU", "RNN"])
def test_unsorted_explicit_hidden(device, kind):
    with jt.flag_scope(**device_flags_for(device)), torch.device(device), forbid_backend_fallbacks():
        model = getattr(torch.nn, kind)(3, 5).to(device)
        x = torch.randn(3, 4, 3, device=device, requires_grad=True)
        packed = pack_padded_sequence(x, [1, 3, 2, 3], enforce_sorted=False)
        h = torch.randn(1, 4, 5, device=device, requires_grad=True)
        hx = (h, torch.randn_like(h, requires_grad=True)) if kind == "LSTM" else h
        jt.sync_all(True)

        # The same packed data in sorted order requires only the batch_sizes read.
        sorted_input = PackedSequence(packed.data, packed.batch_sizes)
        sorted_hx = _permute(hx, [1, 3, 2, 0])
        before = jt.core._host_readback_count()
        ref, ref_state = model(sorted_input, sorted_hx)
        ref_state = _permute(ref_state, [3, 0, 2, 1])
        jt.sync_all(True)
        metadata_reads = jt.core._host_readback_count() - before
        assert metadata_reads <= 1

        before = jt.core._host_readback_count()
        out, state = model(packed, hx)
        jt.sync_all(True)
        assert jt.core._host_readback_count() - before == metadata_reads
        assert isinstance(out, PackedSequence)

        def values(result, hidden):
            outputs = (result.data, *_parts(hidden))
            loss = sum(t.sum() for t in outputs)
            grads = torch.autograd.grad(loss, [packed.data, *_parts(hx)])
            return (*outputs, *grads)

        actual = values(out, state)
        expected = values(ref, ref_state)
        assert len(actual) == len(expected)
        for y, target in zip(actual, expected):
            assert isinstance(y, torch.Tensor) and y.device == x.device
            np.testing.assert_array_equal(y.detach().cpu().numpy(), target.detach().cpu().numpy())


@pytest.mark.parametrize("device", [d for d in get_all_device_types() if d in ("cpu", "cuda")])
@pytest.mark.parametrize("bidirectional", [False, True])
def test_lstm_hidden_only_loss_does_not_flow_through_packed_output(device, bidirectional):
    with jt.flag_scope(**device_flags_for(device)), torch.device(device), forbid_backend_fallbacks():
        torch.manual_seed(0)
        model = torch.nn.LSTM(3, 5, num_layers=2, bidirectional=bidirectional).to(device)
        d = 2 if bidirectional else 1
        x1 = torch.randn(3, 4, 3, device=device, requires_grad=True)
        h1 = torch.randn(2 * d, 4, 5, device=device, requires_grad=True)
        c1 = torch.randn(2 * d, 4, 5, device=device, requires_grad=True)
        packed1 = pack_padded_sequence(x1, [1, 3, 2, 3], enforce_sorted=False)
        out1, (hy1, _) = model(packed1, (h1, c1))
        assert torch.autograd.grad(hy1.sum(), out1.data, allow_unused=True, retain_graph=True) == (None,)
        ref_gx, = torch.autograd.grad(hy1.sum(), x1)

        # Registering a zeroing gradient hook on packed_out.data must not affect hy-only grads.
        x2 = x1.detach().clone().requires_grad_(True)
        h2 = h1.detach().clone().requires_grad_(True)
        c2 = c1.detach().clone().requires_grad_(True)
        packed2 = pack_padded_sequence(x2, [1, 3, 2, 3], enforce_sorted=False)
        out2, (hy2, _) = model(packed2, (h2, c2))
        hook_calls = []

        def _zero_hook(g):
            hook_calls.append(g)
            return torch.zeros_like(g)

        out2.data.register_hook(_zero_hook)
        hy2.sum().backward()
        assert len(hook_calls) == 0
        np.testing.assert_allclose(x2.grad.detach().cpu().numpy(), ref_gx.detach().cpu().numpy(), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("device", [d for d in get_all_device_types() if d in ("cpu", "cuda")])
def test_lstm_packed_output_hook_and_grad_modes(device):
    with jt.flag_scope(**device_flags_for(device)), torch.device(device), forbid_backend_fallbacks():
        model = torch.nn.LSTM(3, 5).to(device)
        x = torch.randn(3, 4, 3, device=device, requires_grad=True)
        hx = tuple(torch.randn(1, 4, 5, device=device, requires_grad=True) for _ in range(2))
        packed = pack_padded_sequence(x, [1, 3, 2, 3], enforce_sorted=False)
        out, (hy, _) = model(packed, hx)
        assert isinstance(out.data, torch.Tensor)
        assert torch.autograd.grad(hy.sum(), out.data, allow_unused=True, retain_graph=True) == (None,)

        calls = []
        out.data.register_hook(calls.append)
        out.data.sum().backward()
        assert len(calls) == 1
        np.testing.assert_array_equal(calls[0].detach().cpu().numpy(), np.ones(out.data.shape))

        # A fresh graph exercises second derivatives through both returned branches.
        packed = pack_padded_sequence(x, [1, 3, 2, 3], enforce_sorted=False)
        out, (hy, _) = model(packed, hx)
        first, = torch.autograd.grad(out.data.sum() + hy.sum(), x, create_graph=True)
        second, = torch.autograd.grad(first.sum(), x)
        values = second.detach().cpu().numpy()
        assert np.isfinite(values).all() and np.any(values)

        with torch.no_grad():
            out, (hy, cy) = model(packed, hx)
            for t in (out.data, hy, cy):
                assert isinstance(t, torch.Tensor) and not t.requires_grad
                t.sync()
