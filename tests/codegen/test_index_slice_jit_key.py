"""Slice keys must describe the same indexing map for reads and writes."""
import numpy as np
import pytest
import jittor as jt
import jittor_utils


@pytest.fixture(scope="module")
def index_key():
    module = jittor_utils.compile_module(r'''
#include "core/var_holder.h"
#include "core/op.h"
namespace jittor {
// @pyjt(index_key)
string index_key(VarHolder* result) {
    auto* op = result->var->input();
    CHECK(op && (string(op->name()) == "getitem" || string(op->name()) == "setitem"));
    ExecutionBackendScope scope(BackendId::Cpu);
    return op->get_jit_key(get_jk());
}
}''', jt.compiler.cc_flags)
    return module.index_key


@pytest.mark.parametrize("dtype", ["float32", "int32"])
@pytest.mark.parametrize("case", ["pair", "reverse", "mixed"])
def test_index_shape_and_broadcast_fields_agree(index_key, dtype, case):
    data = np.arange(60, dtype=dtype).reshape(4, 5, 3)
    rows = np.array([[1], [2]], dtype=np.int32)
    cols = np.array([[0, 3, 2]], dtype=np.int32)
    if case == "pair":
        index = (rows, cols, slice(None))
        fields = ("FOV=0", "VD=2", "VS0=1", "VS1=2", "VST0:int32", "VST1:int32")
    elif case == "reverse":
        index = (slice(None), 3, slice(None, None, -1))
        fields = ("IO1:-1", "VS1:-1", "IO2:1", "VS2:-1")
    else:
        index = (rows, slice(1, 3), 1)
        fields = ("FOV=0", "VD=2", "VS0=3", "VS1:1", "VS2:-1")

    expected = data[index]
    replacement = np.full(expected.shape, 7, dtype=dtype)
    updated = data.copy()
    updated[index] = replacement
    with jt.flag_scope(use_cuda=0):
        key = tuple(jt.array(i) if isinstance(i, np.ndarray) else i for i in index)
        read = jt.ops.getitem(jt.array(data), key)
        write = jt.ops.setitem(jt.array(data.copy()), key, jt.array(replacement))
        read_key, write_key = index_key(read), index_key(write)
        assert read_key.startswith("getitem«Ti:" + dtype)
        assert write_key.startswith("setitem«OP:void«Td:" + dtype + "«BMASK=")
        shared = read_key[read_key.index("«Ti:"):]
        assert shared == write_key[write_key.index("«Ti:"):]
        assert set(fields).issubset(shared.split("«"))
        np.testing.assert_array_equal(read.numpy(), expected)
        np.testing.assert_array_equal(write.numpy(), updated)


def test_non_unit_steps_use_the_runtime_stride_field(index_key):
    data = np.arange(12, dtype=np.float32)
    with jt.flag_scope(use_cuda=0):
        keys = []
        for step in (2, 3, -2):
            index = slice(None, None, step)
            expected = data.copy()
            expected[index] = -3
            write = jt.ops.setitem(jt.array(data.copy()), index,
                                   jt.array(expected[index].copy()))
            keys.append(index_key(write))
            np.testing.assert_array_equal(write.numpy(), expected)
        assert all("VS0:0" in key.split("«") for key in keys)
        assert len(set(keys)) == 1
