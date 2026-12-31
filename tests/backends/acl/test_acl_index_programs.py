"""Advanced indexing compiles by arity and gradient mode, never by value."""

import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime import forbid_backend_fallbacks
from jittor.backends.acl.kernels.ops import getitem_op as index


def test_forward_and_scatter_programs_do_not_alias():
    f1, f2 = index._index_program(1), index._index_program(2)
    assert f1 is not f2 and index._index_program(2) is f2
    assert "op.add(in2, true)" in f2.cuda_src and "op.add(in2," not in f1.cuda_src
    unique = index._index_grad_program(2, False)
    repeated = index._index_grad_program(2, True)
    assert index._index_grad_program(2, True) is repeated
    assert "op.accumulate = true;" in repeated.cuda_src
    assert "op.accumulate = false;" in unique.cuda_src
    assert index._index_grad_program(1, True) is not repeated


def test_same_program_receives_new_tensors(monkeypatch):
    calls = []

    def record(program, inputs, dtypes, shapes):
        calls.append((program, inputs, dtypes, shapes))
        return [jt.empty(shapes[0], dtype=dtypes[0])]

    monkeypatch.setattr(index, "acl_emit", record)
    monkeypatch.setattr(index, "kernel_available", lambda name: True)
    for n in [3, 5]:
        op = index.GetItemACL()
        x = jt.ones((6, 7))
        y = op.execute(x, (jt.arange(n), jt.arange(n)))
        dx, _ = op.grad(y)
        assert tuple(y.shape) == (n,) and tuple(dx.shape) == (6, 7)
    assert len(calls) == 4
    for offset in [0, 1]:
        first, second = calls[offset], calls[offset + 2]
        assert first[0] is second[0]
        assert first[1][0] is not second[1][0]
        assert len(first[1]) == len(second[1]) == 3
        assert tuple(first[1][1].shape) == (3,) and tuple(second[1][1].shape) == (5,)


@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_paired_index_training_repeats_and_negative_indices(dtype):
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("real ACL device required")
    with jt.runtime.scope(use_cuda=1), forbid_backend_fallbacks():
        if not index.kernel_available("IndexPutImplAccumulate"):
            pytest.skip("requires IndexPutImplAccumulate")
        src = np.arange(30, dtype="float32").reshape(5, 6)
        for rows, cols in [([0, 2, 0], [1, 4, 1]), ([-1, -2, 0, 0], [-2, 3, 1, -5])]:
            x = jt.array(src).start_grad()
            r, c = jt.array(rows, dtype=dtype), jt.array(cols, dtype=dtype)
            y = index.GetItemACL()(x, (r, c))
            weights = np.arange(1, 1 + len(rows), dtype="float32")
            grad = jt.grad((y * jt.array(weights)).sum(), x)
            expected = np.zeros_like(src)
            np.add.at(expected, (rows, cols), weights)
            np.testing.assert_array_equal(y.numpy(), src[rows, cols])
            np.testing.assert_array_equal(grad.numpy(), expected)
