"""Segmented embedding bags, including the first-winner max derivative."""

import numpy as np
import pytest

import jittor as jt
from _helpers.capability import require_accelerator
from _helpers.child_process import run_child_script


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def device(request):
    if request.param == "cuda":
        require_accelerator("cuda")
    with jt.flag_scope(use_cuda=int(request.param == "cuda"), backend_fallback="error",
                       auto_convert_64_to_32=0):
        yield request.param


def _check(value, expected, dtype, device):
    assert str(value.dtype) == dtype
    assert tuple(value.shape) == expected.shape
    value.sync()
    if expected.size:
        assert value.location() == ("device" if device == "cuda" else "cpu")
    np.testing.assert_array_equal(value.float32().numpy(), expected)


def _case(device, mode, ids, offsets, *, dtype="float32", index="int32",
          padding=None, last=False):
    # Distinct rows tie on separate columns. The padding row would win every column.
    table = np.array([[-2, -8, -3], [-2, -1, -5], [-7, -1, -3], [9, 9, 9]], np.float32)
    ids = np.asarray(ids, dtype=index)
    raw = ids.ravel()
    if offsets is None:
        segments = [(b * ids.shape[1], (b + 1) * ids.shape[1]) for b in range(len(ids))]
    else:
        ends = offsets[1:] + ([] if last else [len(raw)])
        segments = list(zip(offsets, ends))
    want = np.zeros((len(segments), table.shape[1]), np.float32)
    seed = np.arange(1, want.size + 1, dtype=np.float32).reshape(want.shape)
    dw = np.zeros_like(table)
    factors = (np.arange(len(raw), dtype=np.float32) % 5) - 2
    df = np.zeros_like(factors)
    for b, (lo, hi) in enumerate(segments):
        pos = [i for i in range(lo, hi) if padding is None or raw[i] != padding % len(table)]
        if not pos:
            continue
        rows = raw[pos]
        if mode == "max":
            cols = np.arange(table.shape[1])
            winners = rows[table[rows].argmax(axis=0)]
            want[b] = table[winners, cols]
            dw[winners, cols] += seed[b]
        else:
            for i in pos:
                scale = factors[i] if mode == "weighted" else 1
                want[b] += table[raw[i]] * scale
                dw[raw[i]] += seed[b] / len(pos) if mode == "mean" else seed[b] * scale
                df[i] = table[raw[i]] @ seed[b]
            if mode == "mean":
                want[b] /= len(pos)

    x = jt.array(ids, dtype=index)
    off = None if offsets is None else jt.array(offsets, dtype=index)
    w = jt.array(table).cast(dtype).start_grad()
    ps = None
    targets = [w]
    if mode == "weighted":
        ps = jt.array(factors.reshape(ids.shape)).cast(dtype).start_grad()
        targets.append(ps)
    y = jt.nn.embedding_bag(x, w, off, mode="sum" if ps is not None else mode,
                            per_sample_weights=ps, padding_idx=padding, include_last_offset=last)
    grads = jt.grad((y * jt.array(seed).cast(dtype)).sum(), targets)
    _check(y, want, dtype, device)
    _check(grads[0], dw, dtype, device)
    if ps is not None:
        _check(grads[1], df.reshape(ids.shape), dtype, device)


@pytest.mark.parametrize("mode", ["sum", "mean", "max", "weighted"])
@pytest.mark.parametrize("dtype,index", [("float32", "int64"), ("float16", "int32"),
                                         ("bfloat16", "int64")])
@pytest.mark.parametrize("fixed", [False, True])
def test_values_and_gradients(device, mode, dtype, index, fixed):
    ids = np.array([[1, 0, 3], [3, 3, 3], [2, 1, 3], [2, 2, 3]])
    _case(device, mode, ids if fixed else ids.ravel(),
          None if fixed else [0, 0, 3, 3, 6, 9, 12, 12],
          dtype=dtype, index=index, padding=-1, last=not fixed)


@pytest.mark.parametrize("mode", ["sum", "mean", "max", "weighted"])
def test_offset_boundaries(device, mode):
    for ids, offsets in [
        ([0, 1, 1, 2, 2], [0, 2, 2, 5]),
        ([1, 0, 2], [0, 0, 3]),
        ([2, 1, 0], [0, 3, 3]),
        ([3, 2, 1, 0, 2], [1, 3]),
        ([], [0, 0, 0]),
        ([], []),
        ([1, 2], []),
        (np.empty((3, 0), dtype=np.int32), None),
    ]:
        _case(device, mode, ids, offsets)
    _case(device, mode, [1, 0, 2, 3], [0, 2], last=True)


def test_max_negative_infinity_and_mixed_indices(device):
    x = jt.array([1, 0, 1], dtype="int32")
    offsets = jt.array([0, 0, 3], dtype="int64")
    w = jt.array([[-np.inf, -1.], [-np.inf, -3.]], dtype="float32").start_grad()
    y = jt.nn.embedding_bag(x, w, offsets, mode="max")
    grad = jt.grad(y.sum(), w)
    _check(y, np.array([[0., 0.], [-np.inf, -1.], [0., 0.]]), "float32", device)
    _check(grad, np.array([[0., 1.], [1., 0.]]), "float32", device)


def test_frequency_and_renorm(device):
    w = jt.array([[3., 4.], [0., 5.], [8., 9.]], dtype="float32").start_grad()
    y = jt.nn.embedding_bag(jt.array([0, 1, 0]), w, jt.array([0, 2]),
                            mode="sum", max_norm=2.5, scale_grad_by_freq=True)
    grad = jt.grad(y.sum(), w)
    _check(y, np.array([[1.5, 4.5], [1.5, 2.]]), "float32", device)
    _check(w, np.array([[1.5, 2.], [0., 2.5], [8., 9.]]), "float32", device)
    _check(grad, np.array([[1., 1.], [1., 1.], [0., 0.]]), "float32", device)


def test_no_python_host_reads(device, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("embedding_bag read a device tensor back to Python")

    x = jt.array([0, 1, 1, 2])
    w = jt.ones((3, 4)).start_grad()
    off = jt.array([0, 0, 2, 4])
    with monkeypatch.context() as patch:
        patch.setattr(jt.Var, "item", forbidden)
        patch.setattr(jt.Var, "numpy", forbidden)
        for mode in ("sum", "mean", "max"):
            y = jt.nn.embedding_bag(x, w, off, mode=mode)
            jt.grad(y.sum(), w).sync()


def test_torch_functional(device):
    # The shim must be installed before importing Jittor in a fresh process.
    result = run_child_script("""
import os
import jittor as jt
import torch
import torch.nn.functional as F
import numpy as np

device = os.environ["BAG_DEVICE"]
with jt.flag_scope(use_cuda=int(device == "cuda"), backend_fallback="error"):
    ids = torch.tensor([0, 2, 1, 2], device=device)
    offsets = torch.tensor([0, 2, 2, 4], device=device)
    w = torch.tensor([[-2., -4.], [-3., -1.], [10., 10.]], device=device, requires_grad=True)
    for mode in ("sum", "mean", "max"):
        out = F.embedding_bag(ids, w, offsets, mode=mode, padding_idx=2, include_last_offset=True)
        out.sum().backward()
        out.sync()
        assert out.location() == ("device" if device == "cuda" else "cpu")
        np.testing.assert_array_equal(out.detach().cpu().numpy(), [[-2., -4.], [0., 0.], [-3., -1.]])
        np.testing.assert_array_equal(w.grad.cpu().numpy(), [[1., 1.], [1., 1.], [0., 0.]])
        w.grad = None
    bag = torch.nn.EmbeddingBag(3, 2, mode="sum").to(device)
    with torch.no_grad():
        bag.weight.fill_(2.)
    ps = torch.tensor([1., -1., 1., 2.], device=device, requires_grad=True)
    out = bag(ids, offsets, per_sample_weights=ps)
    out.sum().backward()
    np.testing.assert_array_equal(out.detach().cpu().numpy(), [[0., 0.], [0., 0.], [6., 6.], [0., 0.]])
    np.testing.assert_array_equal(ps.grad.cpu().numpy(), [4., 4., 4., 4.])
""", env={"JITTOR_TORCH_SHIM": "1", "BAG_DEVICE": device}, text=True, merge_stderr=True)
    assert result.returncode == 0, result.stdout
