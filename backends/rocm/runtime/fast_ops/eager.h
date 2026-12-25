// ROCm eager launch ABI shared by the core and the optional HIP extension.
#pragma once
#include <cstddef>
#include <cstdint>
#if !defined(__HIPCC__)
#include <Python.h>
#endif

namespace jittor {
struct IndexFault;
namespace rocm_eager {

enum class Dtype { Float, Half, BFloat, Int, Long };
enum class IndexOp { Gather, Scatter, Add, ZeroAdd };

struct Launchers {
    void (*gelu)(void* stream, Dtype dtype, const void* x, void* y, uint32_t n, bool tanh);
    void (*softmax)(void* stream, Dtype dtype, const void* x, void* y,
                    uint32_t rows, uint32_t width, bool zero_neg_inf);
    void (*layer_norm)(void* stream, Dtype dtype, const void* x, void* y,
                       const void* weight, const void* bias, float scale, float shift,
                       uint32_t rows, uint32_t width, float eps);
    void (*index)(void* stream, Dtype dtype, bool index64, const void* x,
                  const void* indices, void* y, uint32_t n, uint32_t base_extent,
                  uint32_t index_extent, uint32_t inner, int dim, IndexOp op, IndexFault* fault);
};

constexpr char capsule_name[] = "jittor.rocm.eager_launchers.v2";
const Launchers& launchers();

} // namespace rocm_eager

#if !defined(__HIPCC__)
// Host factory implementation lives in the core, sharing its graph and
// allocator ownership. Exposed by the optional eager extension.
// @pyjt(factory)
PyObject* rocm_eager_factory(PyObject* reference_or_shape, PyObject* tensor_type,
                             const char* dtype_name, int device, int fill);
#endif
} // namespace jittor
