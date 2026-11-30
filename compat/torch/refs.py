"""Real reference-operation argument validation used by downstream checkers."""


def _check_close_args(name, a, b, rtol, atol):
    """Validate the shared isclose/allclose arguments (Torch 2.13 contract)."""
    if a.dtype != b.dtype:
        raise ValueError(
            f"{name}: Attempting to compare tensors of different dtypes {a.dtype} and {b.dtype}!")
    if not rtol >= 0:
        raise RuntimeError(
            f"{name}: rtol must be greater than or equal to zero, but got {rtol}!")
    if not atol >= 0:
        raise RuntimeError(
            f"{name}: atol must be greater than or equal to zero, but got {atol}!")
