// ============================================================================
// torch/extension.h  —  Jittor-backed libtorch C++ extension ABI shim
// ----------------------------------------------------------------------------
// Lets a PyTorch C++/CUDA extension (one that #include <torch/extension.h>, uses
// torch::Tensor as a data container, and PYBIND11_MODULE) compile and run on
// Jittor with ZERO dependency on real libtorch.  torch::Tensor wraps a
// jittor::VarHolder*; the Python jittor.Var <-> Tensor bridge uses jittor's own
// pyjt converters.
//
// IMPORTANT: this public header includes NO jittor or CUDA headers.  Jittor's
// headers transitively pull <cuda_runtime.h> (vector_types.h -> float3/int3),
// which clashes with extensions that define their own host-side float3.  So the
// VarHolder is forward-declared here and every jittor/CUDA-touching operation is
// out-of-line in jtorch_aten.cu (compiled by nvcc, linked into each ext .so).
// ============================================================================
#pragma once

#include <cstdint>
#include <cfloat>
#include <climits>
#include <cstring>
#include <cstdio>
#include <cmath>
#include <vector>
#include <string>
#include <sstream>
#include <iostream>
#include <stdexcept>
#include <initializer_list>
#include <memory>
#include <algorithm>
#include <functional>
#include <utility>
#include <tuple>
#include <map>
#include <unordered_map>
#include <limits>
#include <optional>
#include <type_traits>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;   // torch/extension.h exposes this alias for exts

namespace jittor { struct VarHolder; }   // forward — no jittor headers pulled

namespace jtorch {

// torch/at use c10::optional (== std::optional here); exts write at::optional<T>.
template <typename T> using optional = std::optional<T>;
using std::nullopt;

// ------------------------- dtype -------------------------------------------
enum class ScalarType : int8_t {
    Byte = 0, Char = 1, Short = 2, Int = 3, Long = 4,
    Half = 5, Float = 6, Double = 7,
    ComplexHalf = 8, ComplexFloat = 9, ComplexDouble = 10,
    Bool = 11, BFloat16 = 15, UInt16 = 27, UInt32 = 28, UInt64 = 29, Undefined = 127,
};

struct Dtype {
    ScalarType st;
    Dtype(ScalarType s = ScalarType::Undefined) : st(s) {}
    operator ScalarType() const { return st; }
    bool operator==(const Dtype& o) const { return st == o.st; }
    bool operator!=(const Dtype& o) const { return st != o.st; }
    bool operator==(ScalarType o) const { return st == o; }
    bool operator!=(ScalarType o) const { return st != o; }
};

enum class DeviceType : int8_t { CPU = 0, CUDA = 1 };

struct Device {
    DeviceType type_; int index_;
    Device(DeviceType t = DeviceType::CUDA, int idx = -1) : type_(t), index_(idx) {}
    DeviceType type() const { return type_; }
    int index() const { return index_; }
    bool is_cuda() const { return type_ == DeviceType::CUDA; }
    bool is_cpu()  const { return type_ == DeviceType::CPU; }
    bool operator==(const Device& o) const { return type_ == o.type_ && index_ == o.index_; }
};

struct TensorOptions {
    ScalarType dtype_ = ScalarType::Float;
    Device device_;
    bool has_dtype_ = false, has_device_ = false;
    bool requires_grad_ = false, has_requires_grad_ = false;
    TensorOptions() {}
    TensorOptions(ScalarType s) : dtype_(s), has_dtype_(true) {}
    TensorOptions(Dtype d) : dtype_(d.st), has_dtype_(true) {}
    TensorOptions(DeviceType d) : device_(d), has_device_(true) {}
    TensorOptions(Device d) : device_(d), has_device_(true) {}
    TensorOptions dtype(ScalarType s) const { TensorOptions o=*this; o.dtype_=s; o.has_dtype_=true; return o; }
    TensorOptions dtype(Dtype d) const { return dtype(d.st); }
    TensorOptions device(DeviceType d, int index=-1) const { return device(Device(d, index)); }
    TensorOptions device(Device d) const { TensorOptions o=*this; o.device_=d; o.has_device_=true; return o; }
    TensorOptions requires_grad(bool value) const {
        TensorOptions o=*this; o.requires_grad_=value; o.has_requires_grad_=true; return o;
    }
    TensorOptions pinned_memory(bool) const { return *this; }
    ScalarType dtype() const { return dtype_; }
    Device device() const { return device_; }
    bool requires_grad() const { return has_requires_grad_ && requires_grad_; }
};
inline TensorOptions dtype(ScalarType s) { return TensorOptions(s); }
inline TensorOptions dtype(Dtype d) { return TensorOptions(d.st); }
inline TensorOptions device(DeviceType d) { return TensorOptions(d); }
inline TensorOptions device(Device d) { return TensorOptions(d); }

struct IntArrayRef {
    std::vector<int64_t> v;
    IntArrayRef() {}
    // single-element ctor — libtorch's ArrayRef has `ArrayRef(const T& OneElt)`,
    // so exts write torch::empty(0) / torch::full(N, ...) with a bare int meaning
    // a 1-D shape {N} (fused-ssim does `torch::empty(0)`).
    IntArrayRef(int64_t x) : v{x} {}
    IntArrayRef(std::initializer_list<int64_t> l) : v(l) {}
    IntArrayRef(const std::vector<int64_t>& x) : v(x) {}
    IntArrayRef(const int64_t* p, size_t n) : v(p, p + n) {}
    template <size_t N>
    IntArrayRef(const int64_t (&x)[N]) : v(x, x + N) {}
    size_t size() const { return v.size(); }
    int64_t operator[](size_t i) const { return v[i]; }
    const int64_t* data() const { return v.data(); }
    auto begin() const { return v.begin(); }
    auto end() const { return v.end(); }
    std::vector<int64_t> vec() const { return v; }
    bool equals(const IntArrayRef& o) const { return v == o.v; }
};
// shape equality (nvdiffrast compares tensor.sizes() == std::vector<int64_t>)
inline bool operator==(const IntArrayRef& a, const IntArrayRef& b) { return a.equals(b); }
inline bool operator!=(const IntArrayRef& a, const IntArrayRef& b) { return !a.equals(b); }

// Generic ArrayRef<T> (exts pass at::ArrayRef<at::Tensor>{a,b} to check helpers).
// Non-owning view; constructed from initializer_list / vector / pointer+len.
template <typename T>
struct ArrayRef {
    const T* p_ = nullptr; size_t n_ = 0;
    std::vector<T> own_;                       // backs initializer_list/vector ctors
    ArrayRef() {}
    ArrayRef(std::initializer_list<T> l) : own_(l) { p_ = own_.data(); n_ = own_.size(); }
    ArrayRef(const std::vector<T>& x) : own_(x) { p_ = own_.data(); n_ = own_.size(); }
    ArrayRef(const T* p, size_t n) : p_(p), n_(n) {}
    size_t size() const { return n_; }
    bool empty() const { return n_ == 0; }
    const T& operator[](size_t i) const { return p_[i]; }
    const T* begin() const { return p_; }
    const T* end() const { return p_ + n_; }
};

// ------------------------- out-of-line bridge (defined in jtorch_aten.cu) ----
class Tensor;
namespace indexing {
struct NoneType {};
inline constexpr NoneType None{};

struct Slice {
    optional<int64_t> start, stop, step;
    Slice() = default;
    Slice(NoneType, int64_t stop_) : start(nullopt), stop(stop_), step(nullopt) {}
    Slice(optional<int64_t> start_, optional<int64_t> stop_, optional<int64_t> step_ = nullopt)
        : start(start_), stop(stop_), step(step_) {}
};

struct TensorIndex {
    enum Kind { kEllipsis, kSlice, kInteger, kNone } kind = kEllipsis;
    Slice slice;
    int64_t integer = 0;
    TensorIndex(const char* s) {
        if (!s || std::string(s) != "...") {
            throw std::runtime_error("only ellipsis string is supported in Tensor::index shim");
        }
        kind = kEllipsis;
    }
    TensorIndex(Slice s) : kind(kSlice), slice(std::move(s)) {}
    TensorIndex(NoneType) : kind(kNone) {}
    TensorIndex(int64_t i) : kind(kInteger), integer(i) {}
};
} // namespace indexing

namespace detail {
    void*    vh_device_ptr(jittor::VarHolder*);        // device ptr, no cpu-migrate
    int64_t  vh_ndim(jittor::VarHolder*);
    int64_t  vh_size(jittor::VarHolder*, int64_t d);
    void     vh_shape(jittor::VarHolder*, std::vector<int64_t>& out);
    int64_t  vh_numel(jittor::VarHolder*);
    int64_t  vh_dsize(jittor::VarHolder*);
    const char* vh_dtype_name(jittor::VarHolder*);     // "float32" etc.
    bool     vh_is_cuda(jittor::VarHolder*);
    int      vh_device_type(jittor::VarHolder*);        // 0=CPU, 1=CUDA (no migrate)
    int      vh_device_index(jittor::VarHolder*);       // CUDA index, -1 on CPU
    double   vh_item_double(jittor::VarHolder*);
    int64_t  vh_item_int(jittor::VarHolder*);

    // jittor's own current accelerator device -- the one the shim's tensor
    // factories build their Var from, which cudaSetDevice does not move. -1 when
    // there is no accelerator. Extensions reach these through c10/cuda/CUDAGuard.h.
    int      accelerator_current_device();
    void     accelerator_set_current_device(int device);

    Tensor   adopt(jittor::VarHolder* vh, bool owns);  // wrap (owns => deleting)
    jittor::VarHolder* clone_holder(jittor::VarHolder* vh);  // fresh holder, same Var

    // python bridge
    bool     is_jittor_var(void* pyobj);
    bool     pyvar_is_ext_mutable(void* pyobj);
    bool     pyvar_ext_borrow_inputs_enabled();
    bool     pyvar_is_ext_readonly_borrow(void* pyobj);
    Tensor   tensor_from_pyvar(void* pyobj);           // default extension boundary
    Tensor   tensor_from_pyvar_readonly(void* pyobj);  // explicit readonly borrow
    void     commit_tensor_to_pyvar(void* pyobj, const Tensor& t);
    void*    tensor_to_pyvar(const Tensor& t);         // +1 PyObject*

    ScalarType name_to_scalar(const char* n);
}

// ------------------------- Tensor ------------------------------------------
class Tensor {
public:
    std::shared_ptr<jittor::VarHolder> vh_;   // type-erased deleter (incomplete-OK)
    Tensor() {}
    explicit Tensor(std::shared_ptr<jittor::VarHolder> vh) : vh_(std::move(vh)) {}

    bool defined() const { return (bool)vh_; }
    jittor::VarHolder* _vh() const { return vh_.get(); }

    int64_t dim() const { return detail::vh_ndim(vh_.get()); }
    int64_t ndimension() const { return dim(); }
    int64_t numel() const { return detail::vh_numel(vh_.get()); }
    int64_t nbytes() const { return detail::vh_numel(vh_.get()) * detail::vh_dsize(vh_.get()); }
    int64_t element_size() const { return detail::vh_dsize(vh_.get()); }
    int64_t size(int64_t d) const { return detail::vh_size(vh_.get(), d); }
    IntArrayRef sizes() const { IntArrayRef r; detail::vh_shape(vh_.get(), r.v); return r; }
    int64_t stride(int64_t d) const {
        int64_t nd = dim(); if (d < 0) d += nd; int64_t s = 1;
        for (int64_t i = nd - 1; i > d; --i) s *= size(i); return s;
    }
    ScalarType scalar_type() const { return detail::name_to_scalar(detail::vh_dtype_name(vh_.get())); }
    Dtype dtype() const { return Dtype(scalar_type()); }
    Device device() const {
        return detail::vh_device_type(vh_.get())
            ? Device(DeviceType::CUDA, detail::vh_device_index(vh_.get()))
            : Device(DeviceType::CPU, -1);
    }
    int64_t get_device() const {
        return detail::vh_device_type(vh_.get()) ? detail::vh_device_index(vh_.get()) : -1;
    }
    bool is_cuda() const { return detail::vh_device_type(vh_.get()) != 0; }
    // torch's Tensor::is_cpu() — native exts (nvdiffrast NVDR_CHECK_CPU, cumesh
    // xatlas) check host-residency this way. Mirrors device().is_cpu(): uses explicit
    // placement when available, otherwise the native allocator residency.
    bool is_cpu() const { return detail::vh_device_type(vh_.get()) == 0; }
    bool is_pinned() const;
    bool is_contiguous() const { return true; }
    Tensor contiguous() const { return *this; }
    Tensor detach() const { return *this; }   // no autograd graph in this shim
    TensorOptions options() const {
        return TensorOptions(scalar_type()).device(device());
    }

    template <typename T = void>
    T* data_ptr() const { return reinterpret_cast<T*>(detail::vh_device_ptr(vh_.get())); }
    void* data_ptr_void() const { return detail::vh_device_ptr(vh_.get()); }
    // legacy alias: many exts (diff-gaussian-rasterization, simple-knn, fused-ssim)
    // still call .data<T>() (the pre-1.5 spelling of data_ptr<T>()).
    template <typename T = float>
    T* data() const { return reinterpret_cast<T*>(detail::vh_device_ptr(vh_.get())); }

    template <typename T> T item() const {
        // exts use .item<int>()/.item<float>(); magnitudes fit double.
        return (T)detail::vh_item_double(vh_.get());
    }

    Tensor view(IntArrayRef shape) const;
    Tensor view(ScalarType st) const;          // bit-reinterpret to same-width dtype
    Tensor reshape(IntArrayRef shape) const { return view(shape); }
    Tensor transpose(int64_t, int64_t) const {
        throw std::runtime_error("Tensor::transpose is not implemented in the Jittor torch shim");
    }
    Tensor to(Device target) const;
    Tensor cpu() const { return to(DeviceType::CPU); }
    Tensor cuda(int index = -1) const { return to(Device(DeviceType::CUDA, index)); }
    Tensor clone() const;
    // in-place reallocation (diff-gaussian-rasterization's resizeFunctional grows
    // empty byte buffers to the size the rasterizer computes): swaps the underlying
    // Var for a fresh empty one of `shape`, same dtype + device residency. Returns
    // *this so `t.resize_({N}).data_ptr()` chains.
    Tensor& resize_(IntArrayRef shape);
    Tensor operator[](int64_t index) const;   // row i along dim 0 (copy)
    Tensor index(std::initializer_list<indexing::TensorIndex>) const {
        throw std::runtime_error("Tensor::index is not implemented in the Jittor torch shim");
    }
    Tensor& zero_();
    Tensor& fill_(double) {
        throw std::runtime_error("Tensor::fill_ is not implemented in the Jittor torch shim");
    }
    Tensor& copy_(const Tensor&) {
        throw std::runtime_error("Tensor::copy_ is not implemented in the Jittor torch shim");
    }
    const Tensor& copy_(const Tensor&) const {
        throw std::runtime_error("Tensor::copy_ is not implemented in the Jittor torch shim");
    }

    // method-form ATen ops (defined in jtorch_aten.cu; wired on first real use)
    Tensor cumsum(int64_t dim) const;
    std::tuple<Tensor, Tensor> sort(int64_t dim = -1, bool descending = false) const;
    std::tuple<Tensor, Tensor> sort(optional<bool> stable, int64_t dim = -1, bool descending = false) const;
    Tensor argsort(int64_t dim = -1, bool descending = false) const;
    Tensor argsort(bool stable, int64_t dim, bool descending) const;
    // A plain bool overload would compete with int64_t for integer dimensions.
    template <typename B, std::enable_if_t<std::is_same_v<B, bool>, int> = 0>
    Tensor argsort(B stable, int64_t dim = -1) const {
        return argsort(stable, dim, false);
    }
    template <typename B, std::enable_if_t<std::is_same_v<B, bool>, int> = 0>
    std::tuple<Tensor, Tensor> sort(B stable, int64_t dim = -1, bool descending = false) const {
        return sort(optional<bool>(stable), dim, descending);
    }
    Tensor masked_select(const Tensor& mask) const;
    Tensor ne(const Tensor& other) const;
    Tensor ne_scalar(double other) const;      // elementwise self != scalar -> bool mask
};

// elementwise self != scalar -> bool mask (exts compare uint keys to sentinel max)
template <typename S, typename = typename std::enable_if<std::is_arithmetic<S>::value>::type>
inline Tensor operator!=(const Tensor& self, S other) { return self.ne_scalar((double)other); }
inline Tensor operator!=(const Tensor& a, const Tensor& b) { return a.ne(b); }

// device_of(t) -> optional<Device>; nvdiffrast feeds this to OptionalCUDAGuard.
inline optional<Device> device_of(const Tensor& t) {
    if (!t.defined()) return nullopt;
    return t.device();
}

using at_Tensor = Tensor;

// ------------------------- factories (defined in jtorch_aten.cu) ------------
Tensor empty(IntArrayRef size, TensorOptions opt = {});
inline Tensor empty(IntArrayRef size, ScalarType st) { return empty(size, TensorOptions(st)); }
Tensor empty_like(const Tensor& t);
Tensor empty_like(const Tensor& t, TensorOptions opt);
Tensor zeros(IntArrayRef size, TensorOptions opt = {});
inline Tensor zeros(IntArrayRef size, ScalarType st) { return zeros(size, TensorOptions(st)); }
Tensor zeros_like(const Tensor& t);
Tensor zeros_like(const Tensor& t, TensorOptions opt);
Tensor full(IntArrayRef size, double value, TensorOptions opt = {});
inline Tensor full(IntArrayRef size, double value, ScalarType st) { return full(size, value, TensorOptions(st)); }
Tensor ones(IntArrayRef size, TensorOptions opt = {});
inline Tensor ones(IntArrayRef size, ScalarType st) { return ones(size, TensorOptions(st)); }
Tensor from_blob(const void* data, IntArrayRef size, TensorOptions opt = {});
inline Tensor from_blob(const void* data, IntArrayRef size, ScalarType st) { return from_blob(data, size, TensorOptions(st)); }

// a few ATen ops referenced by these exts (defined in jtorch_aten.cu)
Tensor cumsum(const Tensor& self, int64_t dim);
Tensor cumsum(const Tensor& self, int64_t dim, ScalarType out_dtype);
Tensor argsort(const Tensor& self, int64_t dim = -1, bool descending = false);
Tensor argsort(const Tensor& self, bool stable, int64_t dim, bool descending);
std::tuple<Tensor, Tensor> sort(const Tensor& self, optional<bool> stable, int64_t dim = -1, bool descending = false);
std::tuple<Tensor, Tensor> sort(const Tensor& self, int64_t dim = -1, bool descending = false);
template <typename B, std::enable_if_t<std::is_same_v<B, bool>, int> = 0>
Tensor argsort(const Tensor& self, B stable, int64_t dim = -1) {
    return self.argsort(stable, dim);
}
template <typename B, std::enable_if_t<std::is_same_v<B, bool>, int> = 0>
std::tuple<Tensor, Tensor> sort(const Tensor& self, B stable, int64_t dim = -1, bool descending = false) {
    return self.sort(stable, dim, descending);
}
Tensor index_select(const Tensor& self, int64_t dim, const Tensor& index);
inline Tensor reshape(const Tensor& self, IntArrayRef shape) { return self.reshape(shape); }
void sum_out(Tensor& out, const Tensor& self, IntArrayRef dim);
// at::_unique(self, sorted=true, return_inverse=false) -> (unique_values, inverse_indices)
std::tuple<Tensor, Tensor> _unique(const Tensor& self, bool sorted = true, bool return_inverse = false);

} // namespace jtorch

// libtorch's global log-level flag (nvdiffrast's get/set_log_level read/write it).
inline int FLAGS_caffe2_log_level = 1;

// ============================================================================
// expose under torch:: / at:: / c10::
// ============================================================================
#ifdef __CUDACC__
#define JTORCH_HOST_DEVICE __host__ __device__
#else
#define JTORCH_HOST_DEVICE
#endif
namespace c10 {
    JTORCH_HOST_DEVICE inline uint32_t scalar_float_bits(float value) {
#ifdef __CUDA_ARCH__
        return __float_as_uint(value);
#else
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return bits;
#endif
    }
    JTORCH_HOST_DEVICE inline float scalar_bits_float(uint32_t bits) {
#ifdef __CUDA_ARCH__
        return __uint_as_float(bits);
#else
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
#endif
    }
    // CPU extensions use these as value types in data_ptr<T>(), not dtype tags.
    // Keep the public header independent of Jittor/CUDA headers (see above).
    struct Half {
        uint16_t x;
        JTORCH_HOST_DEVICE Half() = default;
        JTORCH_HOST_DEVICE Half(float value) {
            uint32_t bits = scalar_float_bits(value);
            const uint32_t abs_bits = bits & 0x7fffffffu;
            const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
            if (abs_bits > 0x7f800000u) {
                x = static_cast<uint16_t>(sign | 0x7e00u);
            } else if (abs_bits >= 0x7f800000u) {
                x = static_cast<uint16_t>(sign | 0x7c00u);
            } else if (abs_bits > 0x477fefffu) {
                x = static_cast<uint16_t>(sign | 0x7c00u);
            } else if (abs_bits < 0x33000001u) {
                x = sign;
            } else {
                uint32_t exponent = (abs_bits >> 23) & 0xffu;
                uint32_t mantissa = abs_bits & 0x7fffffu;
                uint32_t shift;
                if (exponent > 0x70u) {
                    shift = 13;
                    exponent -= 0x70u;
                } else {
                    shift = 0x7eu - exponent;
                    exponent = 0;
                    mantissa |= 0x800000u;
                }
                const uint32_t half = 1u << (shift - 1);
                const uint32_t remainder = mantissa & ((1u << shift) - 1u);
                mantissa >>= shift;
                if (remainder > half || (remainder == half && (mantissa & 1u))) {
                    ++mantissa;
                    if (!(mantissa & 0x3ffu)) {
                        ++exponent;
                        mantissa = 0;
                    }
                }
                x = static_cast<uint16_t>(sign | (exponent << 10) | mantissa);
            }
        }
        JTORCH_HOST_DEVICE operator float() const {
            const uint32_t sign = (static_cast<uint32_t>(x & 0x8000u)) << 16;
            uint32_t exponent = (x >> 10) & 0x1fu;
            uint32_t mantissa = x & 0x3ffu;
            uint32_t bits;
            if (exponent == 0x1fu) {
                bits = sign | 0x7f800000u | (mantissa ? 0x00400000u : 0u);
            } else if (exponent == 0) {
                if (!mantissa) {
                    bits = sign;
                } else {
                    int e = -14;
                    while (!(mantissa & 0x400u)) { mantissa <<= 1; --e; }
                    bits = sign | (static_cast<uint32_t>(e + 127) << 23)
                         | ((mantissa & 0x3ffu) << 13);
                }
            } else {
                bits = sign | ((exponent + 112u) << 23) | (mantissa << 13);
            }
            return scalar_bits_float(bits);
        }
    };

    struct BFloat16 {
        uint16_t x;
        JTORCH_HOST_DEVICE BFloat16() = default;
        JTORCH_HOST_DEVICE BFloat16(float value) {
            uint32_t bits = scalar_float_bits(value);
            if ((bits & 0x7fffffffu) > 0x7f800000u) {
                x = static_cast<uint16_t>((bits >> 16) | 0x0040u);
            } else {
                x = static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
            }
        }
        JTORCH_HOST_DEVICE operator float() const {
            const uint32_t bits = static_cast<uint32_t>(x) << 16;
            return scalar_bits_float(bits);
        }
    };
    static_assert(sizeof(Half) == 2 && sizeof(BFloat16) == 2, "16-bit scalar ABI");

    using ScalarType = jtorch::ScalarType;
    template <typename T> constexpr ScalarType CppTypeToScalarType() {
        if constexpr (std::is_same_v<T, Half>) return ScalarType::Half;
        else if constexpr (std::is_same_v<T, BFloat16>) return ScalarType::BFloat16;
        else if constexpr (std::is_same_v<T, float>) return ScalarType::Float;
        else if constexpr (std::is_same_v<T, double>) return ScalarType::Double;
        else if constexpr (std::is_same_v<T, uint8_t>) return ScalarType::Byte;
        else if constexpr (std::is_same_v<T, int8_t>) return ScalarType::Char;
        else if constexpr (std::is_same_v<T, int16_t>) return ScalarType::Short;
        else if constexpr (std::is_same_v<T, int32_t>) return ScalarType::Int;
        else if constexpr (std::is_same_v<T, int64_t>) return ScalarType::Long;
        else if constexpr (std::is_same_v<T, bool>) return ScalarType::Bool;
        else {
            static_assert(!std::is_same_v<T, T>, "unsupported C++ scalar type");
            return ScalarType::Undefined;
        }
    }
    using ScalarType = jtorch::ScalarType; using Device = jtorch::Device; using DeviceType = jtorch::DeviceType;
    template <typename T> using optional = jtorch::optional<T>;
    using jtorch::nullopt;
    struct TensorOptions : public jtorch::TensorOptions {
        TensorOptions() = default;
        using jtorch::TensorOptions::TensorOptions;
        TensorOptions(const jtorch::TensorOptions& o) : jtorch::TensorOptions(o) {}
    };
}
namespace jtorch {
// The shim owns a copy of the host values. Convert through the native cast op
// when the requested dtype differs from the initializer's storage type.
namespace detail {
Tensor tensor_from_values(const void* values, int64_t n, ScalarType source, TensorOptions opt);
}
template <typename T>
Tensor tensor(std::initializer_list<T> values, TensorOptions opt = {}) {
    return detail::tensor_from_values(values.begin(), static_cast<int64_t>(values.size()),
                                      c10::CppTypeToScalarType<T>(), opt);
}
namespace detail {
Tensor arange_floating(double start, double end, double step, TensorOptions opt);
template <typename... T>
using FloatingRange = std::enable_if_t<(std::is_arithmetic_v<T> && ...) &&
                                       (std::is_floating_point_v<T> || ...), int>;
}
template <typename A, typename B, typename C, detail::FloatingRange<A, B, C> = 0>
Tensor arange(A start, B end, C step, TensorOptions opt = {}) {
    return detail::arange_floating(start, end, step, opt);
}
template <typename A, typename B, detail::FloatingRange<A, B> = 0>
Tensor arange(A start, B end, TensorOptions opt = {}) {
    return detail::arange_floating(start, end, 1., opt);
}
template <typename A, detail::FloatingRange<A> = 0>
Tensor arange(A end, TensorOptions opt = {}) {
    return detail::arange_floating(0., end, 1., opt);
}
Tensor arange(int64_t start, int64_t end, int64_t step, TensorOptions opt = {});
inline Tensor arange(int64_t start, int64_t end, TensorOptions opt = {}) {
    return arange(start, end, 1, opt);
}
inline Tensor arange(int64_t end, TensorOptions opt = {}) { return arange(0, end, 1, opt); }
}
namespace at {
    inline jtorch::ScalarType typeMetaToScalarType(jtorch::ScalarType type) { return type; }
    using Half = c10::Half; using BFloat16 = c10::BFloat16;
    using Tensor = jtorch::Tensor; using jtorch::IntArrayRef; using jtorch::TensorOptions;
    template <typename T> using ArrayRef = jtorch::ArrayRef<T>;
    using ScalarType = jtorch::ScalarType; using Device = jtorch::Device; using DeviceType = jtorch::DeviceType;
    template <typename T> using optional = jtorch::optional<T>;
    using jtorch::nullopt;
    using jtorch::empty; using jtorch::zeros; using jtorch::ones; using jtorch::full;
    using jtorch::empty_like; using jtorch::zeros_like; using jtorch::from_blob;
    using jtorch::tensor; using jtorch::arange;
    using jtorch::dtype; using jtorch::device; using jtorch::device_of;
    using jtorch::cumsum; using jtorch::argsort; using jtorch::sort; using jtorch::index_select;
    using jtorch::reshape; using jtorch::sum_out; using jtorch::_unique;
    // ScalarType constants (exts use at::kInt / at::kFloat / ...)
    constexpr ScalarType kByte=ScalarType::Byte, kChar=ScalarType::Char, kShort=ScalarType::Short;
    constexpr ScalarType kInt=ScalarType::Int, kLong=ScalarType::Long, kHalf=ScalarType::Half;
    constexpr ScalarType kFloat16=ScalarType::Half, kBFloat16=ScalarType::BFloat16;
    constexpr ScalarType kFloat=ScalarType::Float, kDouble=ScalarType::Double, kBool=ScalarType::Bool;
    constexpr ScalarType kBFloat=ScalarType::BFloat16, kUInt16=ScalarType::UInt16, kUInt32=ScalarType::UInt32, kUInt64=ScalarType::UInt64;
    constexpr DeviceType kCUDA=DeviceType::CUDA, kCPU=DeviceType::CPU;
}
namespace torch {
    using at::typeMetaToScalarType;
    size_t elementSize(jtorch::ScalarType scalar);
    using jtorch::Tensor; using jtorch::IntArrayRef; using jtorch::TensorOptions;
    template <typename T> using ArrayRef = jtorch::ArrayRef<T>;
    using jtorch::Device; using jtorch::Dtype;
    using ScalarType = jtorch::ScalarType; using DeviceType = jtorch::DeviceType;
    template <typename T> using optional = jtorch::optional<T>;
    using jtorch::nullopt; using jtorch::device_of;

    constexpr ScalarType kByte=ScalarType::Byte,   kUInt8=ScalarType::Byte;
    constexpr ScalarType kChar=ScalarType::Char,   kInt8=ScalarType::Char;
    constexpr ScalarType kShort=ScalarType::Short, kInt16=ScalarType::Short;
    constexpr ScalarType kInt=ScalarType::Int,     kInt32=ScalarType::Int;
    constexpr ScalarType kLong=ScalarType::Long,   kInt64=ScalarType::Long;
    constexpr ScalarType kHalf=ScalarType::Half,   kFloat16=ScalarType::Half;
    constexpr ScalarType kBFloat16=ScalarType::BFloat16;
    constexpr ScalarType kFloat=ScalarType::Float, kFloat32=ScalarType::Float;
    constexpr ScalarType kDouble=ScalarType::Double, kFloat64=ScalarType::Double;
    constexpr ScalarType kBool=ScalarType::Bool;
    constexpr ScalarType kBFloat=ScalarType::BFloat16, kUInt16=ScalarType::UInt16, kUInt32=ScalarType::UInt32, kUInt64=ScalarType::UInt64;
    constexpr DeviceType kCUDA=DeviceType::CUDA, kCPU=DeviceType::CPU;

    namespace indexing = jtorch::indexing;

    using jtorch::empty; using jtorch::empty_like; using jtorch::zeros; using jtorch::zeros_like;
    using jtorch::ones; using jtorch::full; using jtorch::from_blob;
    using jtorch::tensor; using jtorch::arange;
    using jtorch::dtype; using jtorch::device;
    using jtorch::cumsum; using jtorch::argsort; using jtorch::sort; using jtorch::index_select;
    using jtorch::reshape; using jtorch::sum_out; using jtorch::_unique;
}

// ---- macros ----------------------------------------------------------------
namespace jtorch { namespace detail {
template <typename... Ts> inline std::string _concat(Ts&&... ts) {
    std::ostringstream os; (void)std::initializer_list<int>{((os << ts), 0)...}; return os.str();
}
}}
// Brace-enclosed form (NOT do/while): usable both as a statement `TORCH_CHECK(x);`
// AND directly before a `}` — nvdiffrast's NVDR_CHECK wraps it as
// `do { TORCH_CHECK(...) } while(0)` with no inner semicolon, so the body must be
// a self-terminating block (the inner `;` after throw stays inside the braces).
#define TORCH_CHECK(cond, ...) { if (!(cond)) throw std::runtime_error(jtorch::detail::_concat("TORCH_CHECK failed: ", #cond, " ", ##__VA_ARGS__)); }
#define TORCH_INTERNAL_ASSERT(cond, ...) TORCH_CHECK(cond, ##__VA_ARGS__)
#define AT_ASSERTM(cond, ...) TORCH_CHECK(cond, ##__VA_ARGS__)
#define AT_ASSERT(cond) TORCH_CHECK(cond)
#define AT_ERROR(...) do { throw std::runtime_error(jtorch::detail::_concat(__VA_ARGS__)); } while (0)
#define TORCH_WARN(...) ((void)0)

// ---- minimal glog/c10-style logging (nvdiffrast uses `LOG(INFO) << ...`) -----
// A sink that swallows the stream and, for INFO/WARNING, prints to stderr only if
// the message severity passes FLAGS_caffe2_log_level (info=0,warn=1,err=2,fatal=3).
namespace jtorch { namespace detail {
enum LogSeverity { kLOG_INFO = 0, kLOG_WARNING = 1, kLOG_ERROR = 2, kLOG_FATAL = 3 };
struct LogSink {
    int sev_; std::ostringstream os_;
    explicit LogSink(int sev) : sev_(sev) {}
    template <typename T> LogSink& operator<<(const T& v) { os_ << v; return *this; }
    ~LogSink() noexcept(false) {
        if (sev_ >= FLAGS_caffe2_log_level) std::cerr << os_.str() << std::endl;
        if (sev_ >= kLOG_FATAL) throw std::runtime_error(os_.str());
    }
};
}} // namespace jtorch::detail
#ifndef INFO
#define INFO    (::jtorch::detail::kLOG_INFO)
#define WARNING (::jtorch::detail::kLOG_WARNING)
#define ERROR   (::jtorch::detail::kLOG_ERROR)
#define FATAL   (::jtorch::detail::kLOG_FATAL)
#endif
#ifndef LOG
#define LOG(sev) (::jtorch::detail::LogSink((int)(sev)))
#endif

// ---- pybind11 type_caster: Python jittor.Var <-> torch::Tensor -------------
namespace pybind11 { namespace detail {
template <> struct type_caster<jtorch::Tensor> {
    PYBIND11_TYPE_CASTER(jtorch::Tensor, _("Tensor"));
    object keepalive;
    bool readonly_arg = false;
    bool mutable_arg = false;
    bool load(handle src, bool) {
        if (!src || src.is_none()) return false;
        if (!jtorch::detail::is_jittor_var(src.ptr())) return false;
        readonly_arg = jtorch::detail::pyvar_is_ext_readonly_borrow(src.ptr());
        mutable_arg = readonly_arg ? false : jtorch::detail::pyvar_is_ext_mutable(src.ptr());
        value = readonly_arg ? jtorch::detail::tensor_from_pyvar_readonly(src.ptr())
                             : jtorch::detail::tensor_from_pyvar(src.ptr());
        keepalive = reinterpret_borrow<object>(src);
        return true;
    }
    ~type_caster() {
        if (mutable_arg && keepalive && value.defined())
            jtorch::detail::commit_tensor_to_pyvar(keepalive.ptr(), value);
    }
    static handle cast(const jtorch::Tensor& t, return_value_policy, handle) {
        if (!t.defined()) { Py_RETURN_NONE; }
        return handle((PyObject*)jtorch::detail::tensor_to_pyvar(t));
    }
};
}} // namespace pybind11::detail
