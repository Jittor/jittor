"""CUDA softmax consumers see row gathers from either native spelling."""
import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.backends.cuda.kernels.nn import softmax_cuda


def test_one_native_index_select_binding():
    assert jt.Var.index_select is jt.index_select
    if jt.compiler.is_cuda:
        assert jt.index_select._native_index_select is jt.misc.index_select
    else:
        assert jt.index_select is jt.misc.index_select
        assert not hasattr(jt.index_select, "_native_index_select")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_record_row_gather_only_on_the_eligible_device(device, monkeypatch):
    cuda = device == "cuda"
    if cuda and not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("CUDA required")
    calls = []
    original = softmax_cuda.record_pending_row_gather

    def record(output, table, index):
        calls.append((output.id, table.id, index.id))
        return original(output, table, index)

    monkeypatch.setattr(softmax_cuda, "record_pending_row_gather", record)
    with jt.runtime.scope(use_cuda=int(cuda)), jt.no_grad(), forbid_backend_fallbacks():
        data = np.arange(24, dtype=np.float32).reshape(6, 4)
        source, index = jt.array(data), jt.array([1, 4, 1])
        if cuda:
            source, index = source.cuda(), index.cuda()
        else:
            source, index = source.cpu(), index.cpu()
        outputs = (jt.index_select(source, 0, index), source.index_select(-2, index))
        if cuda:
            assert calls == [(out.id, source.id, index.id) for out in outputs]
            for out in outputs:
                assert out.id in softmax_cuda._PENDING_ROW_GATHER
        else:
            assert not calls
        for out in outputs:
            out.sync(device_sync=True, weak_sync=False)
            assert out.location() == ("device" if cuda else "cpu")
            np.testing.assert_array_equal(out.numpy(), data[[1, 4, 1]])
        calls.clear()
        column = jt.array([1])
        source.index_select(1, column.cuda() if cuda else column.cpu()).sync()
        assert not calls
