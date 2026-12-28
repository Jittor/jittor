#include "ops/segmented_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops/segmented.h"
#include "type/fp16_compute.h"
#include <cmath>
#include <limits>

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);

SegmentedOp::SegmentedOp(Var* input, Var* offsets, int mode)
    : input(input), offsets(offsets), mode(mode) {
    auto type = input->dtype();
    USER_CHECK(type == ns_float32 || type == ns_float64 ||
               type == ns_float16 || type == ns_bfloat16)
        << "segmented requires floating-point values";
    USER_CHECK(offsets->dtype() == ns_int32 || offsets->dtype() == ns_int64)
        << "segmented offsets must be int32 or int64";
    USER_CHECK(mode >= SegSum && mode <= SegSoftmax) << "invalid segment mode";
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_manual_set_vnbb);
    result = create_output(nullptr, type);
    if (!runtime_flag_no_grad() && !input->is_stop_grad()) {
        offsets->set_flag(VarFlags::_needed_by_backward);
        if (mode == SegMax || mode == SegMin)
            input->set_flag(VarFlags::_needed_by_backward);
        if (mode == SegMax || mode == SegMin || mode == SegSoftmax)
            result->set_flag(VarFlags::_needed_by_backward);
    }
}

SegmentedOp::SegmentedOp(Var* input, Var* offsets, int mode, NanoVector packed,
                         vector<Var*>&& saved)
    : input(input), offsets(offsets), mode(mode), packed(packed),
      // The generated maker still needs saved to attach the input edges.
      backward(true), saved(saved) {
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_manual_set_vnbb);
    result = create_output(nullptr, input->dtype());
}

void SegmentedOp::infer_shape() {
    USER_CHECK(offsets->shape.size() == 1 && offsets->shape[0] >= 1)
        << "segmented requires a nonempty offsets vector";
    if (!backward) packed = input->shape;
    USER_CHECK(packed.size() > 0) << "segmented requires a token axis";
    const int64 segments = offsets->shape[0] - 1;
    USER_CHECK(segments || !packed[0]) << "zero segments require zero tokens";
    NanoVector shape{mode == SegSoftmax ? packed[0] : segments};
    for (int i = 1; i < packed.size(); ++i) shape.push_back(packed[i]);
    if (backward) {
        USER_CHECK(input->shape == shape) << "segmented gradient shape mismatch";
        result->set_shape(packed);
    } else {
        result->set_shape(shape);
    }
}

VarPtr SegmentedOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    USER_CHECK(!backward) << "segmented does not support second-order gradients";
    if (v_index != 0) return nullptr;
    static auto adjoint = op_constructor<VarPtr, Var*, Var*, int, NanoVector,
                                          vector<Var*>&&>("segmented");
    static auto cast = op_constructor<VarPtr, Var*, NanoString>("unary");
    VarPtr converted;
    if (dout->dtype() != input->dtype()) {
        converted = cast(dout, input->dtype());
        dout = converted.ptr;
    }
    vector<Var*> cache;
    if (mode == SegMax || mode == SegMin) cache = {out, input};
    if (mode == SegSoftmax) cache = {out};
    return adjoint(dout, offsets, mode, packed, move(cache));
}

namespace {

template<class T, class A = float>
void cpu_segmented(SegmentedOp& op, int64 segments, int64 width) {
    auto at = [&](int64 i) -> int64 {
        return op.offsets->dtype() == ns_int64 ? op.offsets->ptr<int64>()[i]
                                               : op.offsets->ptr<int32>()[i];
    };
    USER_CHECK(at(0) == 0 && at(segments) == op.packed[0])
        << "segmented offsets must start at zero and end at the token count";
    for (int64 s = 0; s < segments; ++s) {
        USER_CHECK(at(s) <= at(s+1)) << "segmented offsets must be nondecreasing";
    }
    if (!width || !segments || (op.backward && !op.packed[0])) return;
    const T* in = op.input->num ? op.input->ptr<T>() : nullptr;
    const T* y = op.saved.empty() ? nullptr : op.saved[0]->ptr<T>();
    const T* x = op.saved.size() == 2 ? op.saved[1]->ptr<T>() : nullptr;
    T* dst = op.result->num ? op.result->ptr<T>() : nullptr;
    const int mode = op.mode;
    const A inf = std::numeric_limits<A>::infinity();
    for (int64 s = 0; s < segments; ++s) {
        const int64 first = at(s), last = at(s+1), length = last - first;
        for (int64 d = 0; d < width; ++d) {
            const int64 k = s * width + d;
            const int64 begin = first * width + d, end = last * width + d;
            if (op.backward) {
                if (!length) continue;
                if (mode == SegSoftmax) {
                    A dot = 0;
                    for (int64 i = begin; i < end; i += width)
                        dot += A(y[i]) * A(in[i]);
                    for (int64 i = begin; i < end; i += width)
                        dst[i] = T(A(y[i]) * (A(in[i]) - dot));
                } else if (x) {
                    const A best = A(y[k]);
                    auto wins = [best](A v) { return v == best || (v != v && best != best); };
                    int64 count = 0;
                    for (int64 i = begin; i < end; i += width) count += wins(A(x[i]));
                    for (int64 i = begin; i < end; i += width)
                        dst[i] = T(wins(A(x[i])) ? A(in[k]) / count : A(0));
                } else {
                    T grad = T(mode == SegMean ? A(in[k]) / length : A(in[k]));
                    for (int64 i = begin; i < end; i += width) dst[i] = grad;
                }
                continue;
            }
            A a = mode == SegMin ? inf : mode == SegMax || mode == SegSoftmax ? -inf : 0;
            for (int64 i = begin; i < end; i += width) {
                const A v = A(in[i]);
                if (mode == SegSum || mode == SegMean) a += v;
                else a = mode == SegMin ? _min(a, v) : _max(a, v);
            }
            if (mode == SegSoftmax) {
                A sum = 0;
                for (int64 i = begin; i < end; i += width) sum += std::exp(A(in[i]) - a);
                for (int64 i = begin; i < end; i += width)
                    dst[i] = T(std::exp(A(in[i]) - a) / sum);
            } else {
                dst[k] = T(mode == SegMean && length ? a / length : a);
            }
        }
    }
}

} // namespace

void SegmentedOp::run() {
    const int64 segments = offsets->shape[0] - 1;
    int64 width = 1;
    for (int i = 1; i < packed.size(); ++i) width *= packed[i];
    const auto type = input->dtype();
    if (execution_backend() == BackendId::Cpu) {
        if (type == ns_float32) return cpu_segmented<float>(*this, segments, width);
        if (type == ns_float64) return cpu_segmented<double, double>(*this, segments, width);
        if (type == ns_float16) return cpu_segmented<float16>(*this, segments, width);
        return cpu_segmented<bfloat16>(*this, segments, width);
    }
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(IS_ROCM)
    if (execution_backend() == BackendId::Cuda) {
        int dtype = type == ns_float32 ? 0 : type == ns_float16 ? 1 : type == ns_bfloat16 ? 2 : 3;
        auto data = [](Var* v) -> void* { return v->num ? v->ptr<void>() : nullptr; };
        return cuda_fast_segmented(data(input), data(offsets),
            saved.size() == 2 ? data(saved[1]) : nullptr,
            saved.empty() ? nullptr : data(saved[0]), data(result),
            packed[0], segments, width, dtype, offsets->dtype() == ns_int64, mode, backward);
    }
#endif
    USER_ERROR << "segmented requires CPU or CUDA";
}

} // namespace jittor
