"""Precompiled CUDA concat must be measurable without changing its result."""

import numpy as np
import pytest

import jittor as jt
from _helpers.capability import require_accelerator
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.parametrize("pieces", [2, 4, 64])
def test_profile_native_concat(pieces):
    require_accelerator("cuda")
    source = np.arange(64 * 32, dtype=np.float32).reshape(64, 32)
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        x = jt.array(source.copy()).start_grad()
        x.sync()
        with jt.profile_scope(1, 2) as report:
            step = 64 // pieces
            joined = jt.concat([x[i:i + step] for i in range(0, 64, step)], 0)
            joined.sync()
        expected = "native:fast_cat2" if pieces == 2 else "native:fast_cat_n"
        rows = [row for row in report[1:] if row[0] == expected]
        assert len(rows) == 1, report
        assert rows[0][1] == "<precompiled>"
        assert float(rows[0][report[0].index("Count")]) == 2
        assert float(rows[0][report[0].index("TotalTime")]) > 0
        assert joined.location() == "device"
        np.testing.assert_array_equal(joined.numpy(), source)
        np.testing.assert_array_equal(jt.grad((joined * x).sum(), x).numpy(), source * 2)


def test_profile_concat_waits_for_user_stream_producers():
    require_accelerator("cuda")
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        device = jt.current_device()
        previous = jt.core._cuda_user_stream_get_current(device)
        stream = jt.core._cuda_user_stream_create(device)
        try:
            jt.core._cuda_user_stream_set_current(device, stream)
            data = np.arange(64 * 4096, dtype=np.float32).reshape(64, 4096)
            source = jt.array(data)
            left = (source * 3 + 1).sync(False, False)
            right = (source * 2 - 1).sync(False, False)
            with jt.profile_scope(1, 2) as report:
                joined = jt.concat([left, right], 0)
                joined.sync(False, False)
                # No explicit device wait or host read may hide a deferred launch.
                assert jt.core._cuda_user_stream_query(device, stream)
            rows = [row for row in report[1:] if row[0] == "native:fast_cat2"]
            assert len(rows) == 1, report
            assert float(rows[0][report[0].index("Count")]) == 2
            assert joined.location() == "device"
            expected = np.concatenate([data * 3 + 1, data * 2 - 1], axis=0)
            np.testing.assert_array_equal(joined.numpy(), expected)
        finally:
            jt.core._cuda_user_stream_set_current(device, previous)
            jt.core._cuda_user_stream_destroy(device, stream)
