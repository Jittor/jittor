"""Input checks shared by the pooling entry points."""

_LAYOUTS = {3: "(N, C, L)", 4: "(N, C, H, W)", 5: "(N, C, D, H, W)"}


def expect_rank(x, rank, name, *, unbatched=False):
    """Reject an input of the wrong rank before its shape is unpacked.

    Unpacking ``N, C, H, W = x.shape`` first reported a 1-D input as
    "not enough values to unpack (expected 4, got 1)", from inside jittor.
    """
    ndim = len(x.shape)
    if ndim != rank and not (unbatched and ndim == rank - 1):
        # Imported here, on the failing path only: at import time this module
        # would join jittor's import cycle.
        import jittor as jt
        expected = (f"a {rank - 1}-D or {rank}-D input" if unbatched
                    else f"a {rank}-D input {_LAYOUTS[rank]}")
        raise jt.JittorShapeError(
            f"{name} expected {expected}, but got a {ndim}-D input of shape {list(x.shape)}.")
