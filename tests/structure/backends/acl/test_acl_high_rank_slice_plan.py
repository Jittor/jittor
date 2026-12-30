"""Host-independent contract tests for ACL staged high-rank basic slice planning."""

import ast
from pathlib import Path

import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[4] / "backends/acl/kernels/ops/getitem_op.py"


def _load_slice_planner():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    keep_names = {
        "_ACL_MAX_SLICE_RANK",
        "_is_int_index",
        "_normalize_basic_slice",
        "_coalesce_inactive_groups",
        "_plan_slice_stages",
    }
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in keep_names:
            selected.append(node)
        elif isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(name in keep_names for name in targets):
                selected.append(node)
    mod = ast.Module(body=selected, type_ignores=[])
    namespace = {"np": np}
    exec(compile(mod, str(SOURCE), "exec"), namespace)
    return namespace


def _simulate_plan(ns, arr, slices):
    norm = ns["_normalize_basic_slice"](arr.shape, slices)
    assert norm is not None
    begins, ends, steps, out_sizes, squeeze_dims, flips, has_int_last, has_neg_step = norm
    squeeze_set = set(squeeze_dims)
    final_shape = tuple(sz for d, sz in enumerate(out_sizes) if d not in squeeze_set)
    if any(sz == 0 for sz in out_sizes) or any(sz == 0 for sz in arr.shape):
        return np.empty(final_shape, dtype=arr.dtype), []

    stages = ns["_plan_slice_stages"](arr.shape, begins, ends, steps, out_sizes, flips)
    cur = arr.copy()
    for stage_shape, stage_slices, flip_axes, all_unit_step, is_pure_flip in stages:
        assert len(stage_shape) <= 8, f"stage exceeds ACL 8-D cap: {stage_shape}"
        assert len(stage_slices) == len(stage_shape)
        last_step = stage_slices[-1].step
        if last_step is not None and last_step != 1:
            assert len(stage_shape) <= 7, (
                f"stage with last-axis step {last_step} must stay <=7-D so "
                f"StridedSliceAssignV2 expand_dim stays <=8-D: {stage_shape}"
            )
        if all_unit_step:
            assert all(s.step == 1 for s in stage_slices)
        cur = cur.reshape(stage_shape)
        if not is_pure_flip:
            cur = cur[stage_slices]
        if flip_axes:
            cur = np.flip(cur, axis=flip_axes)
    return cur.reshape(final_shape), stages


@pytest.mark.parametrize(
    "shape,slices",
    [
        ((2,) * 9, (slice(0, 1),)),
        ((2,) * 9, (slice(None), slice(None), slice(1, 2))),
        ((2,) * 9, (slice(0, 2, 2),)),
        ((2,) * 8, (Ellipsis, slice(0, 2, 2))),
        ((2,) * 8, (Ellipsis, 1)),
        ((2,) * 9, (slice(None),) * 4 + (1,)),
        ((2,) * 9, (slice(None),)),
        ((2,) * 8, (slice(0, 2, 2),) * 8),
        ((2,) * 9, (slice(0, 1),) * 9),
        ((2,) * 9, (slice(0, 2, 2),) * 9),
        ((2,) * 12, (slice(0, 1), slice(None), slice(1, 2), slice(None), slice(0, 2, 2),
                     slice(None), slice(None), slice(1, 2), slice(None), slice(0, 1),
                     slice(None), slice(0, 2, 2))),
        ((2,) * 12, (slice(0, 2, 2),) * 12),
        ((2,) * 9, (slice(0, 1), slice(None), slice(1, 2), slice(None), slice(0, 1),
                    slice(None), slice(1, 2), slice(None), slice(0, 2, 2))),
        ((2,) * 9, (1, slice(0, 1), Ellipsis, slice(0, 2, 2), 0)),
        ((2,) * 9, (0, 1, 0, 1, 0, 1, 0, 1, 0)),
        ((2,) * 9, (np.int64(1), slice(0, 1), Ellipsis, np.int32(0))),
        ((2,) * 9, (np.uint64(1), slice(0, 1), Ellipsis, np.uint8(0))),
        ((2,) * 7 + (3, 7), (slice(None, None, -1), Ellipsis, slice(6, 0, -2))),
        ((2,) * 9, (slice(None, None, -1), slice(None), slice(1, None, -1), Ellipsis, slice(None, None, -2))),
        ((3, 4), (slice(None, None, -1), slice(None, None, -2))),
        ((2,) * 9, (slice(0, 0),)),
        ((2,) * 9, (slice(2, 1),)),
        ((2, 0, 2, 2, 2, 2, 2, 2, 2), (slice(0, 1),)),
        ((2, 1, 1, 1, 1, 1, 1, 1, 1), (slice(None), 0, 0, 0, 0, 0, 0, 0, 0)),
    ],
)
def test_stage_planner_respects_acl_rank_bounds_and_matches_numpy(shape, slices):
    ns = _load_slice_planner()
    arr = np.arange(int(np.prod(shape)), dtype=np.int32).reshape(shape)
    actual, stages = _simulate_plan(ns, arr, slices)
    expected = arr[slices]
    assert actual.shape == expected.shape
    np.testing.assert_array_equal(actual, expected)
    # 12-D all-stepped must decompose into multiple <=8-D stages.
    if len(shape) == 12 and all(isinstance(s, slice) and s.step == 2 for s in slices):
        assert len(stages) >= 2


def test_normalize_rejects_advanced_indices_and_validates_errors():
    ns = _load_slice_planner()
    normalize = ns["_normalize_basic_slice"]
    shape = (2,) * 9

    assert normalize(shape, (True,)) is None
    assert normalize(shape, (np.bool_(False),)) is None
    assert normalize(shape, ([0, 1],)) is None
    assert normalize(shape, (slice(True, 1),)) is None

    with pytest.raises(ValueError, match="step cannot be zero"):
        normalize(shape, (slice(None, None, 0),))
    with pytest.raises(IndexError, match="out of bounds"):
        normalize(shape, (2,))
    with pytest.raises(IndexError, match="out of bounds"):
        normalize(shape, (-3,))
    with pytest.raises(IndexError, match="single ellipsis"):
        normalize(shape, (Ellipsis, Ellipsis))
    with pytest.raises(IndexError, match="too many indices"):
        normalize(shape, (slice(None),) * 10)
    with pytest.raises(IndexError, match="too many indices"):
        normalize((), (slice(None, None, -1),))
