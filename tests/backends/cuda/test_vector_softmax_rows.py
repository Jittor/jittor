"""Dense and outer-strided rows must agree across vector-width boundaries."""
import numpy as np
import pytest
import jittor as jt

from _helpers.capability import require_accelerator
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("log", [False, True])
def test_vector_softmax_matches_across_outer_layouts(dtype, log):
    require_accelerator("cuda")
    rng = np.random.default_rng(157)
    # The 128-bit loads contain either four FP32 or eight low-precision lanes.
    pack = 4 if dtype == "float32" else 8
    tol = {"float32": 2e-6, "float16": 1e-3, "bfloat16": 8e-3}[dtype]
    with jt.runtime.scope(use_cuda=1), jt.no_grad(), forbid_backend_fallbacks():
        for width in (pack, 32 * pack, 33 * pack, 65 * pack, 1024):
            data = rng.standard_normal((3, 11, width)).astype(np.float32)
            data[0, 0, -1] = np.nan
            data[1, 1, width // 2] = np.inf
            data[2, 2, :] = -np.inf
            data[2, 3, ::2] = -np.inf
            source = jt.array(data).cast(dtype).sync()
            # Swap the outer axes without copying or changing the row stride.
            view = source._strided_view([11, 3, width], [width, 11 * width, 1], 0)
            assert not view._storage_is_contiguous()
            results = []
            for x in (source, view):
                y = jt.nn.softmax(x, dim=-1, log=log).sync()
                assert y.location() == "device" and y.dtype == source.dtype
                results.append(y.float32().numpy().copy())
            np.testing.assert_array_equal(results[1], results[0].transpose(1, 0, 2))
            # The reference uses values rounded to the input dtype only.
            rounded = source.float32().numpy().astype(np.float64)
            with np.errstate(invalid="ignore"):
                shifted = rounded - rounded.max(axis=-1, keepdims=True)
                exps = np.exp(shifted)
                total = exps.sum(axis=-1, keepdims=True)
                ref = shifted - np.log(total) if log else exps / total
            np.testing.assert_allclose(results[0], ref, rtol=tol, atol=tol, equal_nan=True)
