# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""torch.real/torch.imag must recognize a BatchedVar (jittor-core-gaps.md §3.4).

``compat/torch/installers/numerical/complex.py``'s ``real``/``imag`` aliases
only checked ``isinstance(input, (jt.nn.ComplexNumber, jt.Var))`` -- a native
``jt.vmap`` ``BatchedVar`` is neither, so ``torch.real(bv)`` silently returned
``bv`` itself unchanged (mislabeled as "the real part") and ``torch.imag(bv)``
silently returned an all-zero result even for a genuinely complex ``bv``: a
silent wrong-answer bug, not the fail-fast this project otherwise requires.
``BatchedVar.real``/``.imag`` already delegate correctly (python/jittor/
vmap.py's ``_apply_real``/``_apply_imag``); this was purely a recognition gap
in the compat alias.
"""
import numpy as np


def test_real_imag_recognize_batched_var():
    # Native vmap permanently patches grad and matmul. Keep the numerical
    # check out of the worker that also verifies their initial bindings.
    import jittor as jt
    from _helpers.child_process import run_python_child

    grad, matmul = jt.grad, jt.Var.__matmul__
    child = run_python_child([__file__], merge_stderr=True)
    assert child.returncode == 0, child.stdout
    assert "verified batched real and imag" in child.stdout.splitlines(), child.stdout
    assert jt.grad is grad
    assert jt.Var.__matmul__ is matmul


def _check_real_imag_recognize_batched_var():
    import jittor as jt
    import torch

    x = jt.array((np.random.RandomState(0).randn(4, 3)
                  + 1j * np.random.RandomState(1).randn(4, 3)).astype("complex64"))

    real_out = jt.vmap(lambda v: torch.real(v))(x)
    imag_out = jt.vmap(lambda v: torch.imag(v))(x)

    np.testing.assert_allclose(real_out.numpy(), x.numpy().real, atol=1e-5)
    np.testing.assert_allclose(imag_out.numpy(), x.numpy().imag, atol=1e-5)
    # the pre-fix bug: imag() on a BatchedVar returned all zeros regardless
    # of the actual imaginary part.
    assert np.max(np.abs(imag_out.numpy())) > 0.0


def test_vmap_preserves_tuple_list_dict_and_namedtuple_outputs():
    # D-10: per-example vmap fallback must preserve structured outputs and
    # honor per-leaf out_dims instead of flattening through jt.array(r).
    import collections
    import torch

    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

    out_tuple = torch.vmap(lambda row: (row, row.sum()))(x)
    assert isinstance(out_tuple, tuple)
    assert out_tuple[0].tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert out_tuple[1].tolist() == [3.0, 7.0]

    out_transposed = torch.vmap(lambda row: (row, row.sum()), out_dims=(1, 0))(x)
    assert isinstance(out_transposed, tuple)
    assert out_transposed[0].tolist() == [[1.0, 3.0], [2.0, 4.0]]
    assert out_transposed[1].tolist() == [3.0, 7.0]

    out_unbatched = torch.vmap(lambda row: (row, torch.tensor(5.0)), out_dims=(0, None))(x)
    assert out_unbatched[0].tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert out_unbatched[1].item() == 5.0

    out_dict = torch.vmap(lambda row: {"vec": row, "sum": row.sum()},
                          out_dims={"vec": 1, "sum": 0})(x)
    assert isinstance(out_dict, dict)
    assert out_dict["vec"].tolist() == [[1.0, 3.0], [2.0, 4.0]]
    assert out_dict["sum"].tolist() == [3.0, 7.0]

    Pair = collections.namedtuple("Pair", ["first", "rest"])
    out_nested = torch.vmap(lambda row: Pair(row, [row.sum(), row.mean()]))(x)
    assert isinstance(out_nested, Pair)
    assert isinstance(out_nested.rest, list)
    assert out_nested.first.tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert out_nested.rest[0].tolist() == [3.0, 7.0]
    assert out_nested.rest[1].tolist() == [1.5, 3.5]


if __name__ == "__main__":
    _check_real_imag_recognize_batched_var()
    print("verified batched real and imag")
