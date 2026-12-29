"""Native ACL AscendC kernels for complex64 PauliSum contractions."""

from ._code import acl_emit, acl_program

_PROGRAMS = {}


def _program(name, input_count, output_count=1):
    key = (name, input_count, output_count)
    prog = _PROGRAMS.get(key)
    if prog is None:
        prog = acl_program(name, input_count, output_count, attr_code=f'op.jt_name="{name}";')
        _PROGRAMS[key] = prog
    return prog


def _contig(x):
    return x if x._storage_is_contiguous() else x.contiguous()


def pauli_product_acl(state, masks, coeff):
    """Apply a Pauli sum (shared 1D or batched 2D complex64 coefficients) to state [B, N]."""
    state = _contig(state)
    masks = _contig(masks)
    coeff = _contig(coeff)
    return acl_emit(
        _program("PauliProduct", 3, 1),
        [state, masks, coeff],
        [state.dtype],
        [state.shape],
    )[0]


def pauli_fixed_expectation_acl(state, masks, coeff):
    """Compute real <psi| H |psi> for state [B, N] and fixed complex64 coeff [T]."""
    state = _contig(state)
    masks = _contig(masks)
    coeff = _contig(coeff)
    return acl_emit(
        _program("PauliFixedExpectation", 3, 1),
        [state, masks, coeff],
        ["float32"],
        [(int(state.shape[0]),)],
    )[0]


def pauli_overlaps_acl(left, right, masks, phases, *, real_only=False):
    """Compute <left| P_t |right> for [B, N] states -> [B, T] float32 or complex64."""
    left = _contig(left)
    right = _contig(right)
    masks = _contig(masks)
    phases = _contig(phases)
    out_dtype = "float32" if real_only else left.dtype
    return acl_emit(
        _program("PauliOverlaps", 4, 1),
        [left, right, masks, phases],
        [out_dtype],
        [(int(left.shape[0]), int(masks.shape[0]))],
    )[0]


def pauli_dm_expectation_acl(rho, masks, coeff, weights=None, *, moments=False, real_only=False):
    """Compute density-matrix Tr(P_t rho) or weighted trace -> [B, cols]."""
    rho = _contig(rho)
    masks = _contig(masks)
    coeff = _contig(coeff)
    inputs = [rho, masks, coeff]
    if weights is not None:
        inputs.append(_contig(weights))
    cols = int(masks.shape[0]) if moments else 1
    out_dtype = "float32" if real_only else rho.dtype
    return acl_emit(
        _program("PauliDMExpectation", len(inputs), 1),
        inputs,
        [out_dtype],
        [(int(rho.shape[0]), cols)],
    )[0]


def pauli_dm_scatter_acl(g, masks, coeff, size):
    """Adjoint of density-matrix Pauli expectation -> [B, size, size] complex64."""
    g = _contig(g)
    masks = _contig(masks)
    coeff = _contig(coeff)
    size = int(size)
    return acl_emit(
        _program("PauliDMScatter", 3, 1),
        [g, masks, coeff],
        [coeff.dtype],
        [(int(g.shape[0]), size, size)],
    )[0]
