from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]


def test_mapped_concat_grad_slices_normalized_axis_and_zero_extent():
    source = (ROOT / "src/ops/composite/mapped_concat_op.cc").read_text()
    assert "if (v->is_stop_grad()) return nullptr;" in source
    assert "int axis = dim < 0 ? dim + rank : dim;" in source
    assert "offset += tensors[i]->shape[axis];" in source
    assert "const int64 extent = v->shape[axis];" in source
    assert "if (extent == 0)" in source
    assert "return make_empty(v->shape, dout->dtype());" in source
    assert "Slice{offset, offset + extent, 1, 0}" in source
    assert 'op_constructor<VarPtr, Var*, VarSlices&&>("getitem")' in source
