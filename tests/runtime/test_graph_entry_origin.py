"""Each nested Python binding owns its cached launch location."""


def test_nested_binding_restores_launch_origin():
    import jittor as jt
    import jittor_utils

    probe = jittor_utils.compile_module(r'''
#include "runtime/async_exec.h"
#include "runtime/launch_diagnostics.h"
namespace jittor {
// @pyjt(inner_origin)
uint64 inner_origin() { return capture_launch_origin(); }

// @pyjt(outer_origin)
vector<uint64> outer_origin(PyObject* callback) {
    GraphEntryScope entry;
    auto first = capture_launch_origin();
    PyObjHolder nested(PyObject_CallObject(callback, nullptr));
    auto inner = PyLong_AsUnsignedLongLong(nested.obj);
    uint64 masked;
    {
        LaunchOriginScope unknown(0);
        masked = capture_launch_origin();
    }
    return {first, inner, masked, entry.launch_origin, capture_launch_origin()};
}
}
''', jt.compiler.cc_flags)

    def nested():
        return probe.inner_origin()

    outer, inner, masked, cached, restored = probe.outer_origin(nested)
    assert outer and inner and outer != inner
    assert masked == 0
    assert cached == restored == outer
