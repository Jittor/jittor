// jtorch_aten.cu — ALL jittor/CUDA-touching code for the shim (one copy per ext
// .so). Compiled by nvcc. The public torch/extension.h stays jittor/CUDA-free so
// it never drags float3/int3 into extension TUs.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <atomic>
#include <cstdio>
#include <vector>
#include <memory>
#include <map>

// Core headers are spelled with the directory they live in: the extension
// build puts `<jittor>/src` on the include path, not each of its children, and
// `ops/array_op.h` / `ops/getitem_op.h` no longer exist -- nothing here used
// them. `pyjt` moved under `src/bindings`.
#include "core/common.h"
#include "core/var.h"
#include "core/var_holder.h"
#include "core/executor.h"
#include "ops/op_register.h"
#include "mem/allocator.h"
#include "runtime/device.h"
#include "bindings/pyjt/py_obj_holder.h"
#include "bindings/pyjt/py_converter.h"

#include <torch/extension.h>   // interface (forward-declares jittor::VarHolder)

#include <c10/cuda/CUDAGuard.h>

namespace jtorch {

static bool env_truthy(const char* name) {
    const char* v = std::getenv(name);
    if (!v || !*v) return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
           std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "yes") == 0 ||
           std::strcmp(v, "YES") == 0 || std::strcmp(v, "on") == 0 ||
           std::strcmp(v, "ON") == 0;
}

static bool env_falsey(const char* name) {
    const char* v = std::getenv(name);
    if (!v || !*v) return false;
    return std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 ||
           std::strcmp(v, "FALSE") == 0 || std::strcmp(v, "no") == 0 ||
           std::strcmp(v, "NO") == 0 || std::strcmp(v, "off") == 0 ||
           std::strcmp(v, "OFF") == 0;
}

static bool torch_ext_stats_enabled() {
    static const bool enabled = env_truthy("JITTOR_TORCH_EXT_STATS") ||
                                env_truthy("JITTOR_TORCH_EXT_PROFILE");
    return enabled;
}

#define JT_STRINGIFY_IMPL(x) #x
#define JT_STRINGIFY(x) JT_STRINGIFY_IMPL(x)
#ifdef TORCH_EXTENSION_NAME
static const char* torch_ext_module_name() { return JT_STRINGIFY(TORCH_EXTENSION_NAME); }
#elif defined(JTORCH_EXTENSION_MODULE_NAME)
static const char* torch_ext_module_name() { return JT_STRINGIFY(JTORCH_EXTENSION_MODULE_NAME); }
#else
static const char* torch_ext_module_name() { return "unknown"; }
#endif

struct TorchExtStats {
    std::atomic<long long> input_total{0};
    std::atomic<long long> input_clone_count{0};
    std::atomic<long long> input_clone_bytes{0};
    std::atomic<long long> input_readonly_borrow_count{0};
    std::atomic<long long> input_readonly_borrow_bytes{0};
    std::atomic<long long> input_mutable_borrow_count{0};
    std::atomic<long long> input_mutable_borrow_bytes{0};
    std::atomic<long long> input_global_borrow_count{0};
    std::atomic<long long> input_global_borrow_bytes{0};
    std::atomic<long long> input_empty_count{0};
    std::atomic<long long> force_cpu_count{0};
    std::atomic<long long> force_cpu_bytes{0};
    std::atomic<long long> direct_readonly_count{0};
    std::atomic<long long> direct_readonly_bytes{0};
    std::atomic<long long> output_count{0};
    std::atomic<long long> output_bytes{0};
    std::atomic<long long> mutable_commit_count{0};
    std::atomic<long long> mutable_commit_bytes{0};
    std::atomic<long long> data_ptr_fast_count{0};
    std::atomic<long long> data_ptr_fast_bytes{0};
    std::atomic<long long> data_ptr_sync_count{0};
    std::atomic<long long> data_ptr_sync_bytes{0};
    std::atomic<long long> metadata_fast_count{0};
    std::atomic<long long> metadata_sync_count{0};
    std::atomic<long long> native_scalar_index_count{0};
    std::atomic<long long> host_scalar_index_count{0};
    std::atomic<long long> host_scalar_index_bytes{0};
    std::atomic<long long> dtype_view_native_count{0};
    std::atomic<long long> dtype_view_native_bytes{0};
    std::atomic<long long> dtype_view_host_count{0};
    std::atomic<long long> dtype_view_host_bytes{0};
    std::atomic<long long> host_fallback_copy_count{0};
    std::atomic<long long> host_fallback_copy_bytes{0};
    std::atomic<long long> full_memset_count{0};
    std::atomic<long long> full_memset_bytes{0};
};

static TorchExtStats& torch_ext_stats() {
    static TorchExtStats* stats = new TorchExtStats();
    return *stats;
}

static inline void stat_add(std::atomic<long long>& counter, long long value = 1) {
    if (__builtin_expect(torch_ext_stats_enabled(), 0))
        counter.fetch_add(value, std::memory_order_relaxed);
}

static inline void stat_add_if(bool enabled, std::atomic<long long>& counter, long long value = 1) {
    if (enabled)
        counter.fetch_add(value, std::memory_order_relaxed);
}

static inline long long vh_nbytes_for_stats(jittor::VarHolder* vh) {
    if (!vh || !vh->var)
        return 0;
    return (long long)vh->var->num * (long long)vh->var->dtype().dsize();
}

#define JT_STAT_LOAD(name) stats.name.load(std::memory_order_relaxed)
struct TorchExtStatsReporter {
    ~TorchExtStatsReporter() {
        if (!torch_ext_stats_enabled())
            return;
        TorchExtStats& stats = torch_ext_stats();
        long long activity =
            JT_STAT_LOAD(input_total) + JT_STAT_LOAD(direct_readonly_count) +
            JT_STAT_LOAD(output_count) + JT_STAT_LOAD(data_ptr_fast_count) +
            JT_STAT_LOAD(data_ptr_sync_count) + JT_STAT_LOAD(host_fallback_copy_count);
        if (!activity)
            return;
        const char* path = std::getenv("JITTOR_TORCH_EXT_STATS_FILE");
        FILE* fp = (path && *path) ? std::fopen(path, "a") : stderr;
        if (!fp)
            fp = stderr;
        std::fprintf(fp,
            "[jtorch-ext-stats] module=%s "
            "input_total=%lld input_clone=%lld input_clone_bytes=%lld "
            "readonly_borrow=%lld readonly_borrow_bytes=%lld "
            "mutable_borrow=%lld mutable_borrow_bytes=%lld "
            "global_borrow=%lld global_borrow_bytes=%lld input_empty=%lld "
            "force_cpu=%lld force_cpu_bytes=%lld "
            "direct_readonly=%lld direct_readonly_bytes=%lld "
            "output=%lld output_bytes=%lld mutable_commit=%lld mutable_commit_bytes=%lld "
            "data_ptr_fast=%lld data_ptr_fast_bytes=%lld "
            "data_ptr_sync=%lld data_ptr_sync_bytes=%lld "
            "metadata_fast=%lld metadata_sync=%lld "
            "native_scalar_index=%lld host_scalar_index=%lld host_scalar_index_bytes=%lld "
            "dtype_view_native=%lld dtype_view_native_bytes=%lld "
            "dtype_view_host=%lld dtype_view_host_bytes=%lld "
            "host_fallback_copy=%lld host_fallback_copy_bytes=%lld "
            "full_memset=%lld full_memset_bytes=%lld\n",
            torch_ext_module_name(),
            JT_STAT_LOAD(input_total), JT_STAT_LOAD(input_clone_count), JT_STAT_LOAD(input_clone_bytes),
            JT_STAT_LOAD(input_readonly_borrow_count), JT_STAT_LOAD(input_readonly_borrow_bytes),
            JT_STAT_LOAD(input_mutable_borrow_count), JT_STAT_LOAD(input_mutable_borrow_bytes),
            JT_STAT_LOAD(input_global_borrow_count), JT_STAT_LOAD(input_global_borrow_bytes),
            JT_STAT_LOAD(input_empty_count),
            JT_STAT_LOAD(force_cpu_count), JT_STAT_LOAD(force_cpu_bytes),
            JT_STAT_LOAD(direct_readonly_count), JT_STAT_LOAD(direct_readonly_bytes),
            JT_STAT_LOAD(output_count), JT_STAT_LOAD(output_bytes),
            JT_STAT_LOAD(mutable_commit_count), JT_STAT_LOAD(mutable_commit_bytes),
            JT_STAT_LOAD(data_ptr_fast_count), JT_STAT_LOAD(data_ptr_fast_bytes),
            JT_STAT_LOAD(data_ptr_sync_count), JT_STAT_LOAD(data_ptr_sync_bytes),
            JT_STAT_LOAD(metadata_fast_count), JT_STAT_LOAD(metadata_sync_count),
            JT_STAT_LOAD(native_scalar_index_count),
            JT_STAT_LOAD(host_scalar_index_count), JT_STAT_LOAD(host_scalar_index_bytes),
            JT_STAT_LOAD(dtype_view_native_count), JT_STAT_LOAD(dtype_view_native_bytes),
            JT_STAT_LOAD(dtype_view_host_count), JT_STAT_LOAD(dtype_view_host_bytes),
            JT_STAT_LOAD(host_fallback_copy_count), JT_STAT_LOAD(host_fallback_copy_bytes),
            JT_STAT_LOAD(full_memset_count), JT_STAT_LOAD(full_memset_bytes));
        if (fp != stderr)
            std::fclose(fp);
    }
};
static TorchExtStatsReporter torch_ext_stats_reporter;
#undef JT_STAT_LOAD

static bool torch_ext_sync_data_ptr_enabled() {
    if (env_truthy("JITTOR_TORCH_EXT_SYNC_BOUNDARY"))
        return true;
    if (env_falsey("JITTOR_TORCH_EXT_ASYNC_DATA_PTR"))
        return true;
    return env_truthy("JITTOR_TORCH_EXT_SYNC_DATA_PTR");
}

static bool torch_ext_sync_return_enabled() {
    if (env_truthy("JITTOR_TORCH_EXT_SYNC_BOUNDARY"))
        return true;
    if (env_falsey("JITTOR_TORCH_EXT_ASYNC_RETURN"))
        return true;
    return env_truthy("JITTOR_TORCH_EXT_SYNC_RETURN");
}

static bool torch_ext_borrow_inputs_enabled() {
    if (env_truthy("JITTOR_TORCH_EXT_SYNC_BOUNDARY") ||
        env_truthy("JITTOR_TORCH_EXT_COPY_INPUTS") ||
        env_falsey("JITTOR_TORCH_EXT_UNSAFE_BORROW_INPUTS") ||
        env_falsey("JITTOR_TORCH_EXT_BORROW_INPUTS"))
        return false;
    return env_truthy("JITTOR_TORCH_EXT_UNSAFE_BORROW_INPUTS") ||
           env_truthy("JITTOR_TORCH_EXT_BORROW_INPUTS");
}

bool pyvar_ext_borrow_inputs_enabled() {
    return torch_ext_borrow_inputs_enabled();
}

static bool torch_ext_fast_metadata_enabled() {
    if (env_truthy("JITTOR_TORCH_EXT_SYNC_BOUNDARY") ||
        env_truthy("JITTOR_TORCH_EXT_SYNC_METADATA") ||
        env_falsey("JITTOR_TORCH_EXT_UNSAFE_FAST_METADATA") ||
        env_falsey("JITTOR_TORCH_EXT_FAST_METADATA"))
        return false;
    return env_truthy("JITTOR_TORCH_EXT_UNSAFE_FAST_METADATA") ||
           env_truthy("JITTOR_TORCH_EXT_FAST_METADATA");
}

static bool torch_ext_native_scalar_index_enabled() {
    if (env_truthy("JITTOR_TORCH_EXT_HOST_INDEX"))
        return false;
    return !env_falsey("JITTOR_TORCH_EXT_NATIVE_INDEX");
}

static bool torch_ext_dtype_view_native_enabled() {
    return !env_falsey("JITTOR_TORCH_EXT_DTYPE_VIEW_NATIVE");
}

static void sync_for_storage(jittor::VarHolder* vh) {
    vh->sync(/*device_sync=*/false, /*weak_sync=*/false);
}

static void sync_for_data_ptr(jittor::VarHolder* vh) {
    vh->sync(/*device_sync=*/torch_ext_sync_data_ptr_enabled(),
             /*weak_sync=*/false);
}

// --------- dtype mapping ----------------------------------------------------
static const char* scalar_to_jt(ScalarType s) {
    switch (s) {
        case ScalarType::Byte:   return "uint8";
        case ScalarType::Char:   return "int8";
        case ScalarType::Short:  return "int16";
        case ScalarType::Int:    return "int32";
        case ScalarType::Long:   return "int64";
        case ScalarType::Half:   return "float16";
        case ScalarType::BFloat16:return "bfloat16";
        case ScalarType::Float:  return "float32";
        case ScalarType::Double: return "float64";
        case ScalarType::Bool:   return "bool";
        case ScalarType::UInt16: return "uint16";
        case ScalarType::UInt32: return "uint32";
        case ScalarType::UInt64: return "uint64";
        default: throw std::runtime_error("jtorch: unsupported ScalarType");
    }
}
static int64_t scalar_size(ScalarType s) {
    switch (s) {
        case ScalarType::Byte:
        case ScalarType::Char:
        case ScalarType::Bool:
            return 1;
        case ScalarType::Short:
        case ScalarType::Half:
        case ScalarType::BFloat16:
        case ScalarType::UInt16:
            return 2;
        case ScalarType::Int:
        case ScalarType::Float:
        case ScalarType::UInt32:
            return 4;
        case ScalarType::Long:
        case ScalarType::Double:
        case ScalarType::UInt64:
            return 8;
        default:
            return 0;
    }
}
ScalarType detail::name_to_scalar(const char* n) {
    std::string s(n);
    if (s=="uint8")  return ScalarType::Byte;
    if (s=="int8")   return ScalarType::Char;
    if (s=="int16")  return ScalarType::Short;
    if (s=="int32")  return ScalarType::Int;
    if (s=="int64")  return ScalarType::Long;
    if (s=="float16")return ScalarType::Half;
    if (s=="bfloat16")return ScalarType::BFloat16;
    if (s=="float32")return ScalarType::Float;
    if (s=="float64")return ScalarType::Double;
    if (s=="bool")   return ScalarType::Bool;
    if (s=="uint16") return ScalarType::UInt16;
    if (s=="uint32") return ScalarType::UInt32;
    if (s=="uint64") return ScalarType::UInt64;
    throw std::runtime_error("jtorch: unknown jittor dtype " + s);
}
static jittor::NanoString to_ns(ScalarType s) { return jittor::NanoString(scalar_to_jt(s)); }
static jittor::NanoVector to_nv(const std::vector<int64_t>& s) {
    jittor::NanoVector nv; for (auto d : s) nv.push_back(d); return nv;
}
static jittor::NanoVector to_nv(const IntArrayRef& s) { return to_nv(s.v); }

// --------- Var construction via jittor's "empty" op -------------------------
// Select the graph target before constructing an op. Moving storage alone
// leaves the Var on the ambient backend for subsequent graph operations.
static jittor::TensorPlacement placement_for(Device device) {
    if (device.is_cpu())
        return jittor::TensorPlacement({jittor::BackendId::Cpu, 0});
    int index = device.index() == -1 ? jittor::current_device() : device.index();
    if (index < 0 || index >= jittor::get_device_count())
        throw std::runtime_error("Invalid CUDA device index " + std::to_string(index));
    return jittor::TensorPlacement({jittor::BackendId::Cuda, index});
}

static Device factory_device(const TensorOptions& opt) {
    if (opt.has_device_) return opt.device();
    auto placement = jittor::current_tensor_placement();
    if (placement.explicit_backend)
        return placement.device.backend == jittor::BackendId::Cpu
            ? Device(DeviceType::CPU) : Device(DeviceType::CUDA, placement.device.index);
    return jittor::runtime_use_cuda() ? DeviceType::CUDA : DeviceType::CPU;
}

static jittor::VarHolder* make_empty_vh(const jittor::NanoVector& shape, ScalarType st) {
    static auto maker = jittor::get_op_info("empty")
        .get_constructor<jittor::VarPtr, jittor::NanoVector, jittor::NanoString>();
    jittor::VarPtr vp = maker(shape, to_ns(st));
    return new jittor::VarHolder(std::move(vp));
}
static jittor::VarHolder* make_copy_vh(jittor::Var* src) {
    static auto maker = jittor::get_op_info("copy")
        .get_constructor<jittor::VarPtr, jittor::Var*>();
    jittor::VarPtr vp = maker(src);
    return new jittor::VarHolder(std::move(vp));
}
static jittor::VarHolder* make_reinterpret_view_vh(jittor::Var* src, const jittor::NanoVector& shape, ScalarType st) {
    static auto maker = jittor::get_op_info("reinterpret_view")
        .get_constructor<jittor::VarPtr, jittor::Var*, jittor::NanoVector, jittor::NanoString>();
    jittor::VarPtr vp = maker(src, shape, to_ns(st));
    return new jittor::VarHolder(std::move(vp));
}
static jittor::VarHolder* make_var(const jittor::NanoVector& shape, ScalarType st, Device device,
                                    bool requires_grad=false) {
    jittor::TensorPlacementScope scope(placement_for(device));
    jittor::VarHolder* vh = make_empty_vh(shape, st);
    if (device.is_cpu()) {
        vh->var->set_flag(jittor::VarFlags::_host_resident);
        sync_for_storage(vh);
    }
    // Torch factories are frozen unless TensorOptions explicitly asks for a
    // trainable leaf. Jittor's native empty op has the opposite historical
    // default, so normalize it at the extension boundary.
    if (requires_grad)
        vh->start_grad();
    else
        vh->stop_grad();
    return vh;
}

// ArrayOp owns the host bytes and uses its construction placement for the
// upload. Settle it before exposing storage to an external kernel.
static Tensor var_from_host_dev(const void* host, const jittor::NanoVector& shape,
                                ScalarType st, Device device) {
    jittor::TensorPlacementScope scope(placement_for(device));
    static auto maker = jittor::get_op_info("array")
        .get_constructor<jittor::VarPtr, const void*, jittor::NanoVector, jittor::NanoString>();
    jittor::VarPtr vp = maker(host, shape, to_ns(st));
    if (device.is_cpu()) vp->set_flag(jittor::VarFlags::_host_resident);
    Tensor t = detail::adopt(new jittor::VarHolder(std::move(vp)), true);
    sync_for_storage(t._vh());
    return t;
}

// --------- detail bridge helpers --------------------------------------------
namespace detail {

// A readback can temporarily leave an explicitly CUDA Var on the host.
// Recover its own device before returning a pointer, including on fast paths.
// Unplaced native Vars continue to expose their current storage.
static void* storage_ptr(jittor::VarHolder* vh) {
    auto* var = vh->var;
    if (var->placement.explicit_backend) {
        if (var->placement.device.backend == jittor::BackendId::Cuda) {
            if (!vh->resident_on_target_accelerator())
                return reinterpret_cast<void*>(vh->device_ptr_ready());
        } else if (var->placement.device.backend == jittor::BackendId::Cpu &&
                   var->allocator && var->allocator->is_cuda()) {
            jittor::migrate_to_cpu(var, jittor::cpu_allocator);
        }
    }
    return var->mem_ptr;
}

void data_ptrs(std::initializer_list<Tensor> tensors, void** out) {
    std::vector<jittor::VarHolder*> vhs;
    std::vector<size_t> pending_indices;
    vhs.reserve(tensors.size());
    pending_indices.reserve(tensors.size());
    bool collect_stats = torch_ext_stats_enabled();
    bool device_sync = torch_ext_sync_data_ptr_enabled();
    size_t i = 0;
    for (const auto& t : tensors) {
        if (!t.defined()) {
            out[i++] = nullptr;
            continue;
        }
        jittor::VarHolder* vh = t._vh();
        if (!vh || !vh->var || vh->var->num == 0) {
            out[i++] = nullptr;
            continue;
        }
        long long nbytes = collect_stats ? vh_nbytes_for_stats(vh) : 0;
        if (!device_sync && vh->var->mem_ptr && vh->var->allocator) {
            stat_add_if(collect_stats, torch_ext_stats().data_ptr_fast_count);
            stat_add_if(collect_stats, torch_ext_stats().data_ptr_fast_bytes, nbytes);
            out[i++] = storage_ptr(vh);
            continue;
        }
        stat_add_if(collect_stats, torch_ext_stats().data_ptr_sync_count);
        stat_add_if(collect_stats, torch_ext_stats().data_ptr_sync_bytes, nbytes);
        vhs.push_back(vh);
        pending_indices.push_back(i++);
    }
    if (!vhs.empty())
        jittor::sync(vhs, device_sync, false);
    for (size_t j = 0; j < vhs.size(); ++j) {
        out[pending_indices[j]] = storage_ptr(vhs[j]);
    }
}

void* vh_device_ptr(jittor::VarHolder* vh) {
    // torch returns a NULL data_ptr for an empty (0-element) tensor, and exts
    // dispatch on it: diff-gaussian-rasterization passes empty cov3D_precomp /
    // colors_precomp tensors and branches `if (cov3D_precomp != nullptr)` /
    // `if (colors_precomp == nullptr)` to pick precomputed-vs-(SH/scale) paths.
    // A jittor empty Var has a non-null mem_ptr, which would silently select the
    // wrong (garbage precomputed) branch -> degenerate covariance + black image.
    // Mirror torch: 0-element tensor -> nullptr.
    if (vh->var->num == 0) return nullptr;
    // Materialize pending work without an extra device barrier unless the
    // caller explicitly requested synchronous pointer access.
    bool collect_stats = torch_ext_stats_enabled();
    long long nbytes = collect_stats ? vh_nbytes_for_stats(vh) : 0;
    if (!torch_ext_sync_data_ptr_enabled() && vh->var->mem_ptr && vh->var->allocator) {
        stat_add_if(collect_stats, torch_ext_stats().data_ptr_fast_count);
        stat_add_if(collect_stats, torch_ext_stats().data_ptr_fast_bytes, nbytes);
        return storage_ptr(vh);
    }
    stat_add_if(collect_stats, torch_ext_stats().data_ptr_sync_count);
    stat_add_if(collect_stats, torch_ext_stats().data_ptr_sync_bytes, nbytes);
    sync_for_data_ptr(vh);
    return storage_ptr(vh);
}
int64_t vh_ndim(jittor::VarHolder* vh) { return vh->var->shape.size(); }
int64_t vh_size(jittor::VarHolder* vh, int64_t d) {
    int64_t nd = vh->var->shape.size(); if (d < 0) d += nd; return vh->var->shape[d];
}
void vh_shape(jittor::VarHolder* vh, std::vector<int64_t>& out) {
    auto& sh = vh->var->shape; for (int i = 0; i < (int)sh.size(); i++) out.push_back(sh[i]);
}
int64_t vh_numel(jittor::VarHolder* vh) { return vh->var->num; }
int64_t vh_dsize(jittor::VarHolder* vh) { return vh->var->dtype().dsize(); }
const char* vh_dtype_name(jittor::VarHolder* vh) { return vh->var->dtype().to_cstring(); }
bool vh_is_cuda(jittor::VarHolder* vh) {
    if (vh->var->placement.explicit_backend)
        return vh->var->placement.device.backend == jittor::BackendId::Cuda;
    if (vh->var->allocator && vh->var->mem_ptr)
        return vh->var->allocator->is_cuda();
    if (torch_ext_fast_metadata_enabled() && vh->var->allocator) {
        stat_add(torch_ext_stats().metadata_fast_count);
        return vh->var->allocator->is_cuda();
    }
    stat_add(torch_ext_stats().metadata_sync_count);
    sync_for_data_ptr(vh);
    return vh->var->allocator && vh->var->allocator->is_cuda();
}
bool vh_allocator_is_cuda(jittor::VarHolder* vh) {
    return vh && vh->var && vh->var->allocator && vh->var->allocator->is_cuda();
}
int vh_device_type(jittor::VarHolder* vh) {
    return vh_is_cuda(vh) ? 1 : 0;
}
int vh_device_index(jittor::VarHolder* vh) {
    // torch::Tensor::device().index(): the Var's own CUDA device, reported
    // rather than invented. Extensions guard their launches with
    // `at::cuda::CUDAGuard{q.device()}`, so hardcoding 0 here made every
    // non-zero-index tensor guard device 0 -- see c10/cuda/CUDAGuard.h.
    if (!vh || !vh->var || vh_device_type(vh) == 0) return -1;
    if (vh->var->placement.explicit_backend) return vh->var->placement.device.index;
    int index = vh->var->device_id;
    if (index < 0) index = jittor::current_device();
    return index < 0 ? 0 : index;
}

// jittor's own current device -- what the tensor factories above build their Var
// from. cudaSetDevice does not move it, so an extension on cuda:1 would otherwise
// get its out/rng/accum buffers on cuda:0 (see c10/cuda/CUDAGuard.h).
int accelerator_current_device() { return jittor::current_device(); }

void accelerator_set_current_device(int device) {
    if (device < 0) return;
    if (jittor::current_device() != device) jittor::set_current_device(device);
}

double vh_item_double(jittor::VarHolder* vh) {
    jittor::ItemData d = vh->item(); std::string n = d.dtype.to_cstring();
    if (n == "float32") { float f; std::memcpy(&f, &d.data, 4); return f; }
    if (n == "float64") { double f; std::memcpy(&f, &d.data, 8); return f; }
    return (double)d.data;
}
int64_t vh_item_int(jittor::VarHolder* vh) { return vh->item().data; }

static void _delete_vh(jittor::VarHolder* p) { delete p; }
static void _noop_vh(jittor::VarHolder*) {}

Tensor adopt(jittor::VarHolder* vh, bool owns) {
    std::shared_ptr<jittor::VarHolder> sp(vh, owns ? &_delete_vh : &_noop_vh);
    return Tensor(sp);
}
jittor::VarHolder* clone_holder(jittor::VarHolder* vh) { return new jittor::VarHolder(vh->var); }

// `torch.Tensor` under the shim is a *subclass* of the native Var type, so the
// extension boundary has to accept subclasses. An exact-type test rejected
// every tensor a user builds through the torch API -- which is all of them --
// with "q must be a Jittor Var".
static inline bool is_var_object(PyObject* pyobj) {
    return pyobj && PyObject_TypeCheck(pyobj, &jittor::PyjtVarHolder.ht_type);
}
bool is_jittor_var(void* obj) {
    return is_var_object((PyObject*)obj);
}
bool pyvar_is_ext_mutable(void* obj) {
    PyObject* pyobj = (PyObject*)obj;
    if (!is_var_object(pyobj))
        return false;
    PyObject* attr = PyObject_GetAttrString(pyobj, "_jittor_torch_ext_mutable");
    if (!attr) {
        PyErr_Clear();
        return false;
    }
    int ok = PyObject_IsTrue(attr);
    Py_DECREF(attr);
    return ok == 1;
}
static bool pyvar_flag(void* obj, const char* name) {
    PyObject* pyobj = (PyObject*)obj;
    if (!is_var_object(pyobj))
        return false;
    PyObject* attr = PyObject_GetAttrString(pyobj, name);
    if (!attr) {
        PyErr_Clear();
        return false;
    }
    int ok = PyObject_IsTrue(attr);
    Py_DECREF(attr);
    return ok == 1;
}
bool pyvar_is_ext_readonly_borrow(void* obj) {
    return pyvar_flag(obj, "_jittor_torch_ext_readonly_borrow");
}
static bool pyvar_force_cpu(void* obj) {
    return pyvar_flag(obj, "_jittor_torch_force_cpu");
}
void commit_tensor_to_pyvar(void* obj, const Tensor& t) {
    if (!obj || !t.defined())
        return;
#ifdef HAS_CUDA
    if (torch_ext_sync_return_enabled())
        cudaDeviceSynchronize();
#endif
    PyObject* pyobj = (PyObject*)obj;
    if (!is_var_object(pyobj))
        return;
    bool collect_stats = torch_ext_stats_enabled();
    stat_add_if(collect_stats, torch_ext_stats().mutable_commit_count);
    if (collect_stats && t.defined())
        stat_add_if(collect_stats, torch_ext_stats().mutable_commit_bytes,
                    (long long)t.numel() * t.element_size());
    jittor::VarHolder* dst = jittor::from_py_object<jittor::VarHolder*>(pyobj);
    Tensor settled = t.clone();
    jittor::VarHolder* src = settled._vh();
    if (!src || !src->var || dst->var == src->var)
        return;

    jittor::Var* old_var = dst->var;
    jittor::Var* new_var = src->var;

    // Match VarHolder::assign's attribute preservation, but transfer ownership
    // from the temporary settled holder to the original Python holder.  Calling
    // assign() with a stack/temporary VarHolder is unsafe: the temporary holder's
    // destructor would later unlink/release the Var now owned by `dst`.
    new_var->name = std::move(old_var->name);
    if (old_var->is_stop_grad())
        new_var->set_stop_grad();
    // `_stop_fuse` is a Var-private flag, so it goes through Var::flag /
    // Var::set_flag like `_explicit_requires_grad` below: the shared flag word
    // cannot say which kind of node owns a kind-private bit.
    if (old_var->flag(jittor::VarFlags::_stop_fuse))
        new_var->set_flag(jittor::VarFlags::_stop_fuse);
    if (old_var->flag(jittor::VarFlags::_explicit_requires_grad))
        new_var->set_flag(jittor::VarFlags::_explicit_requires_grad);

    src->release_from_holders();  // remove temp holder from hold_vars; keep liveness
    src->var = nullptr;           // transfer the temp holder's liveness to dst
    dst->release_holder();
    old_var->release_both_liveness();
    dst->var = new_var;
    dst->own_holder();
}
Tensor tensor_from_pyvar(void* obj) {
    jittor::VarHolder* vh = jittor::from_py_object<jittor::VarHolder*>((PyObject*)obj);
    Tensor borrowed = adopt(vh, /*owns=*/false);    // python owns it; we borrow
    bool collect_stats = torch_ext_stats_enabled();
    long long nbytes = (collect_stats && borrowed.defined()) ? (long long)borrowed.numel() * borrowed.element_size() : 0;
    stat_add_if(collect_stats, torch_ext_stats().input_total);
    if (pyvar_force_cpu(obj) && borrowed.defined()) {
        stat_add_if(collect_stats, torch_ext_stats().force_cpu_count);
        stat_add_if(collect_stats, torch_ext_stats().force_cpu_bytes, nbytes);
        if (pyvar_is_ext_readonly_borrow(obj)) {
            stat_add_if(collect_stats, torch_ext_stats().input_readonly_borrow_count);
            stat_add_if(collect_stats, torch_ext_stats().input_readonly_borrow_bytes, nbytes);
            return borrowed;
        }
        if (pyvar_is_ext_mutable(obj)) {
            stat_add_if(collect_stats, torch_ext_stats().input_mutable_borrow_count);
            stat_add_if(collect_stats, torch_ext_stats().input_mutable_borrow_bytes, nbytes);
            return borrowed;
        }
        jittor::NanoVector nv = to_nv(borrowed.sizes());
        if (borrowed.numel() == 0)
            return adopt(make_var(nv, borrowed.scalar_type(), DeviceType::CPU), true);
        int64_t nbytes = borrowed.numel() * detail::vh_dsize(borrowed._vh());
        if (!detail::vh_is_cuda(borrowed._vh()))
            return var_from_host_dev(detail::vh_device_ptr(borrowed._vh()), nv,
                                     borrowed.scalar_type(), DeviceType::CPU);
        std::unique_ptr<char[]> host(new char[nbytes]);
        cudaMemcpy(host.get(), detail::vh_device_ptr(borrowed._vh()), nbytes,
                   cudaMemcpyDeviceToHost);
        return var_from_host_dev(host.get(), nv, borrowed.scalar_type(), DeviceType::CPU);
    }
    if (pyvar_is_ext_readonly_borrow(obj)) {
        stat_add_if(collect_stats, torch_ext_stats().input_readonly_borrow_count);
        stat_add_if(collect_stats, torch_ext_stats().input_readonly_borrow_bytes, nbytes);
        return borrowed;
    }
    if (pyvar_is_ext_mutable(obj)) {
        stat_add_if(collect_stats, torch_ext_stats().input_mutable_borrow_count);
        stat_add_if(collect_stats, torch_ext_stats().input_mutable_borrow_bytes, nbytes);
        return borrowed;
    }
    if (torch_ext_borrow_inputs_enabled()) {
        stat_add_if(collect_stats, torch_ext_stats().input_global_borrow_count);
        stat_add_if(collect_stats, torch_ext_stats().input_global_borrow_bytes, nbytes);
        return borrowed;
    }
    // BAKE the input into a SETTLED jittor "array" Var before the ext's kernel
    // reads it. A lazy/intermediate input (e.g. fused-ssim's rendered image =
    // clamp(rasterizer_output), or any value computed several ops before this
    // ext call) lives in a jittor buffer that the executor may recycle/alias —
    // notably the autograd-TAPED input (not a hold_var) whose block the ext's own
    // torch::zeros_like outputs can reuse, so the async kernel reads corrupted
    // data -> intermittent NaN/illegal-address. A settled array Var is a graph
    // leaf with its own stable storage (proven: materialised inputs are 0/N NaN
    // vs lazy 5/8). Autograd is taped on the PYTHON side (the Function's inputs),
    // so the kernel reading a data-identical settled copy does NOT detach grads.
    // Empty (0-elem, e.g. the rasterizer's placeholder colors/cov3D) stay as-is —
    // their data_ptr must remain null for the ext's `!= nullptr` dispatch.
    if (!borrowed.defined() || borrowed.numel() == 0) {
        stat_add_if(collect_stats, torch_ext_stats().input_empty_count);
        return borrowed;
    }
    stat_add_if(collect_stats, torch_ext_stats().input_clone_count);
    stat_add_if(collect_stats, torch_ext_stats().input_clone_bytes, nbytes);
    return borrowed.clone();   // graph-tracked settled copy, residency kept
}
Tensor tensor_from_pyvar_readonly(void* obj) {
    jittor::VarHolder* vh = jittor::from_py_object<jittor::VarHolder*>((PyObject*)obj);
    bool collect_stats = torch_ext_stats_enabled();
    stat_add_if(collect_stats, torch_ext_stats().direct_readonly_count);
    stat_add_if(collect_stats, torch_ext_stats().direct_readonly_bytes,
                collect_stats ? vh_nbytes_for_stats(vh) : 0);
    return adopt(vh, /*owns=*/false);
}
static PyObject* loaded_torch_tensor_type() {
    // Do not import torch here: extension return conversion can run during an
    // import. Use the deployed facade only when it is already initialized.
    PyObject* module = PyDict_GetItemString(PyImport_GetModuleDict(), "torch");
    if (!module)
        return nullptr;
    PyObject* type = PyObject_GetAttrString(module, "Tensor");
    if (!type) {
        PyErr_Clear();
        return nullptr;
    }
    if (!PyType_Check(type) ||
            !PyType_IsSubtype(reinterpret_cast<PyTypeObject*>(type),
                              &jittor::PyjtVarHolder.ht_type)) {
        Py_DECREF(type);
        return nullptr;
    }
    return type;  // new reference
}

void* tensor_to_pyvar(const Tensor& t) {
    // Ext kernels launch on stream 0 through the c10 stream shim. Returning
    // without a global device barrier lets the next Jittor stream-0 op consume
    // this output in order. Do NOT bake here: baking output[i] runs jittor ops
    // mid-return that can disturb sibling outputs. Downstream stability is
    // handled by tensor_from_pyvar baking the way IN. Set
    // JITTOR_TORCH_EXT_SYNC_RETURN=1 or JITTOR_TORCH_EXT_SYNC_BOUNDARY=1 for
    // conservative debugging.
#ifdef HAS_CUDA
    if (torch_ext_sync_return_enabled())
        cudaDeviceSynchronize();
#endif
    bool collect_stats = torch_ext_stats_enabled();
    if (collect_stats && t.defined()) {
        stat_add_if(collect_stats, torch_ext_stats().output_count);
        stat_add_if(collect_stats, torch_ext_stats().output_bytes,
                    (long long)t.numel() * t.element_size());
    }
    // An extension can return a newly allocated Tensor after the Python
    // frontend scope which supplied its arguments has ended. Preserve the
    // already-loaded torch facade for that conversion instead of exposing a
    // raw jittor_core.Var without torch methods such as data_ptr().
    PyObject* selected = jittor::current_tensor_frontend_type();
    bool native_selected = selected ==
        reinterpret_cast<PyObject*>(&jittor::PyjtVarHolder.ht_type);
    Py_DECREF(selected);
    PyObject* frontend = native_selected ? loaded_torch_tensor_type() : nullptr;
    PyObject* token = nullptr;
    if (frontend) {
        try {
            token = jittor::set_tensor_frontend_type(frontend);
        } catch (...) {
            Py_DECREF(frontend);
            throw;
        }
    }

    PyObject* result = nullptr;
    try {
        result = jittor::to_py_object<jittor::VarHolder*>(clone_holder(t._vh()));
    } catch (...) {
        if (token) {
            try {
                jittor::reset_tensor_frontend_type(token);
            } catch (...) {
                PyErr_Clear();
            }
            Py_DECREF(token);
        }
        Py_XDECREF(frontend);
        throw;
    }
    if (token) {
        try {
            jittor::reset_tensor_frontend_type(token);
        } catch (...) {
            Py_DECREF(result);
            Py_DECREF(token);
            Py_DECREF(frontend);
            throw;
        }
        Py_DECREF(token);
    }
    Py_XDECREF(frontend);
    return (void*)result;
}

} // namespace detail

// --------- Tensor methods ---------------------------------------------------
Tensor Tensor::view(IntArrayRef shape) const {
    static auto maker = jittor::get_op_info("reshape")
        .get_constructor<jittor::VarPtr, jittor::Var*, jittor::NanoVector>();
    jittor::VarPtr vp = maker(_vh()->var, to_nv(shape));
    return detail::adopt(new jittor::VarHolder(std::move(vp)), true);
}
Tensor Tensor::operator[](int64_t i) const {
    // row i along dim 0, as a copy (these exts index for reads/.item()).
    std::vector<int64_t> sh; detail::vh_shape(_vh(), sh);
    int64_t n0 = sh.empty() ? 1 : sh[0];
    if (i < 0) i += n0;
    std::vector<int64_t> sub(sh.begin() + (sh.empty() ? 0 : 1), sh.end());
    int64_t rest = 1; for (auto d : sub) rest *= d;
    int64_t esz = detail::vh_dsize(_vh());
    bool cuda = detail::vh_is_cuda(_vh());
    if (cuda && rest == 1 && torch_ext_native_scalar_index_enabled()) {
        stat_add(torch_ext_stats().native_scalar_index_count);
        static auto maker = jittor::get_op_info("getitem")
            .get_constructor<jittor::VarPtr, jittor::Var*, jittor::VarSlices&&>();
        jittor::VarSlices vs(1);
        vs.slices[0].set_int(i);
        jittor::VarPtr vp = maker(_vh()->var, std::move(vs));
        return detail::adopt(new jittor::VarHolder(std::move(vp)), true);
    }
    char* src = (char*)detail::vh_device_ptr(_vh()) + i * rest * esz;
    jittor::NanoVector nv = to_nv(IntArrayRef(sub));
    // Build a graph-tracked Var from the row (NOT empty()+cudaMemcpy(D2D), whose
    // result is NOT graph-settled, so a later .item()/sync re-runs the lazy empty
    // op and reads garbage — e.g. flex_gemm's `prefix_sum[-1].item<int32_t>()`
    // sizing a dynamic conv output returned INT_MIN). Stage through a host buffer
    // and migrate back to the device so residency is preserved (the bridge checks
    // is_cuda on tensors handed to triton kernels).
    int64_t nbytes = rest * esz;
    if (!cuda) return var_from_host_dev(src, nv, scalar_type(), DeviceType::CPU);
    stat_add(torch_ext_stats().host_scalar_index_count);
    stat_add(torch_ext_stats().host_scalar_index_bytes, nbytes);
    std::unique_ptr<char[]> host(new char[nbytes]);
    cudaMemcpy(host.get(), src, nbytes, cudaMemcpyDeviceToHost);
    return var_from_host_dev(host.get(), nv, scalar_type(), device());
}
Tensor Tensor::to(Device target) const {
    auto placement = placement_for(target);
    const auto* src = _vh()->var;
    if (src->placement == placement && (!target.is_cpu() || src->device_id == -1))
        return *this;
    jittor::TensorPlacementScope scope(placement);
    return detail::adopt(_vh()->to_device(target.is_cpu() ? -1 : placement.device.index), true);
}
Tensor Tensor::clone() const {
    bool cuda = detail::vh_is_cuda(_vh());
    jittor::NanoVector nv = to_nv(sizes());
    // Settled, graph-tracked clone (survives a later .item()/sync), residency
    // preserved — see operator[] for why a raw empty()+cudaMemcpy(D2D) is unsafe.
    if (cuda) return detail::adopt(make_copy_vh(_vh()->var), true);
    return var_from_host_dev(detail::vh_device_ptr(_vh()), nv, scalar_type(), DeviceType::CPU);
}
Tensor Tensor::view(ScalarType st) const {
    int64_t old_sz = detail::vh_dsize(_vh());
    int64_t new_sz = scalar_size(st);
    int64_t bytes = numel() * old_sz;
    if (new_sz <= 0 || bytes % new_sz != 0)
        throw std::runtime_error("jtorch::Tensor::view(dtype) requires byte-compatible dtype");
    bool cuda = detail::vh_is_cuda(_vh());
    std::vector<int64_t> sh;
    detail::vh_shape(_vh(), sh);
    if (sh.empty()) {
        if (old_sz != new_sz)
            throw std::runtime_error("jtorch::Tensor::view(dtype) cannot change itemsize on a scalar");
    } else {
        int64_t last_bytes = sh.back() * old_sz;
        if (last_bytes % new_sz != 0)
            throw std::runtime_error("jtorch::Tensor::view(dtype) requires last dimension byte-compatible dtype");
        sh.back() = last_bytes / new_sz;
    }
    jittor::NanoVector nv = to_nv(sh);
    if (bytes == 0)
        return detail::adopt(make_var(nv, st, device()), true);
    if (torch_ext_dtype_view_native_enabled()) {
        stat_add(torch_ext_stats().dtype_view_native_count);
        stat_add(torch_ext_stats().dtype_view_native_bytes, bytes);
        return detail::adopt(make_reinterpret_view_vh(_vh()->var, nv, st), true);
    }
    if (!cuda)
        return var_from_host_dev(detail::vh_device_ptr(_vh()), nv, st, DeviceType::CPU);
    stat_add(torch_ext_stats().dtype_view_host_count);
    stat_add(torch_ext_stats().dtype_view_host_bytes, bytes);
    std::unique_ptr<char[]> host(new char[bytes]);
    cudaMemcpy(host.get(), detail::vh_device_ptr(_vh()), bytes, cudaMemcpyDeviceToHost);
    return var_from_host_dev(host.get(), nv, st, device());
}
Tensor& Tensor::resize_(IntArrayRef shape) {
    // in-place reallocation: swap the underlying Var for a fresh uninitialised one
    // of `shape`, preserving dtype + device residency. (diff-gaussian-rasterizer's
    // resizeFunctional starts buffers at {0} kByte then grows them to the exact
    // byte count the rasterizer needs, then reads .data_ptr().) New storage is a
    // plain empty op — no copy of the (discarded) old contents, matching torch's
    // resize_ which does not preserve data when the element count changes.
    *this = detail::adopt(make_var(to_nv(shape), scalar_type(), device()), true);
    return *this;
}

Tensor& Tensor::zero_() {
    int64_t nbytes = numel() * detail::vh_dsize(_vh());
    if (nbytes == 0)
        return *this;
    void* p = data_ptr_void();
    if (detail::vh_allocator_is_cuda(_vh())) {
        c10::cuda::CUDAGuard guard(device());
        cudaError_t status = cudaMemset(p, 0, nbytes);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    } else std::memset(p, 0, nbytes);
    return *this;
}

// --------- factories (device-aware: CUDA default, CPU honored) --------------
Tensor empty(IntArrayRef size, TensorOptions opt) {
    ScalarType st = opt.has_dtype_ ? opt.dtype_ : ScalarType::Float;
    return detail::adopt(make_var(to_nv(size), st, factory_device(opt),
                                  opt.has_requires_grad_ && opt.requires_grad_), true);
}
static TensorOptions like_options(const Tensor& t, TensorOptions opt) {
    if (!opt.has_device_) opt = opt.device(t.device());
    if (!opt.has_dtype_) opt = opt.dtype(t.scalar_type());
    return opt;
}
Tensor empty_like(const Tensor& t) { return empty_like(t, {}); }
Tensor empty_like(const Tensor& t, TensorOptions opt) {
    return empty(t.sizes(), like_options(t, opt));
}
Tensor zeros(IntArrayRef size, TensorOptions opt) {
    Tensor t = empty(size, opt);
    t.zero_();
    return t;
}
Tensor zeros_like(const Tensor& t) { return zeros_like(t, {}); }
Tensor zeros_like(const Tensor& t, TensorOptions opt) {
    return zeros(t.sizes(), like_options(t, opt));
}

template <typename T>
static Tensor _full_typed(IntArrayRef size, T value, TensorOptions opt, ScalarType st) {
    Tensor t = empty(size, opt.dtype(st));
    int64_t n = t.numel();
    if (n == 0)
        return t;
    void* p = t.data_ptr_void();
    if (detail::vh_allocator_is_cuda(t._vh())) {
        std::unique_ptr<T[]> host(new T[n]);
        for (int64_t i = 0; i < n; ++i) host[i] = value;
        cudaMemcpy(p, host.get(), n * sizeof(T), cudaMemcpyHostToDevice);
    } else {
        T* hp = (T*)p; for (int64_t i = 0; i < n; ++i) hp[i] = value;
    }
    return t;
}
static Tensor _full_memset(IntArrayRef size, TensorOptions opt, ScalarType st, int byte_value) {
    Tensor t = empty(size, opt.dtype(st));
    int64_t nbytes = t.numel() * detail::vh_dsize(t._vh());
    if (nbytes) {
        stat_add(torch_ext_stats().full_memset_count);
        stat_add(torch_ext_stats().full_memset_bytes, nbytes);
        c10::cuda::CUDAGuard guard(t.device());
        auto status = cudaMemset(t.data_ptr_void(), byte_value, nbytes);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
    return t;
}
static Tensor _full_bfloat16(IntArrayRef size, double value, TensorOptions opt) {
    Tensor t = empty(size, opt.dtype(ScalarType::BFloat16));
    int64_t n = t.numel();
    if (n == 0)
        return t;
    void* p = t.data_ptr_void();
    std::unique_ptr<__nv_bfloat16[]> host(new __nv_bfloat16[n]);
    __nv_bfloat16 v = __float2bfloat16((float)value);
    for (int64_t i = 0; i < n; ++i) host[i] = v;
    if (detail::vh_allocator_is_cuda(t._vh())) cudaMemcpy(p, host.get(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    else std::memcpy(p, host.get(), n * sizeof(__nv_bfloat16));
    return t;
}
// Saturating double->unsigned cast: the sentinel uint{32,64}_max the flex_gemm
// hashmap kernels pass through full()'s double `value` rounds above the type max,
// so clamp at/above-max to the exact max and floor negatives to 0.
template <typename U>
static inline U _sat_uint(double value) {
    if (!(value > 0.0)) return (U)0;
    double cap = (double)std::numeric_limits<U>::max();
    if (value >= cap) return std::numeric_limits<U>::max();
    return (U)value;
}
Tensor full(IntArrayRef size, double value, TensorOptions opt) {
    ScalarType st = opt.has_dtype_ ? opt.dtype_ : ScalarType::Float;
    if (value == 0.0 && !std::signbit(value))
        return zeros(size, opt.dtype(st));
    bool explicit_cuda = opt.has_device_ && opt.device().is_cuda();
    if (explicit_cuda) {
        // Sparse kernels commonly initialize unsigned sentinel tensors to max().
        if (st == ScalarType::UInt16 && _sat_uint<uint16_t>(value) == std::numeric_limits<uint16_t>::max())
            return _full_memset(size, opt, st, 0xff);
        if (st == ScalarType::UInt32 && _sat_uint<uint32_t>(value) == std::numeric_limits<uint32_t>::max())
            return _full_memset(size, opt, st, 0xff);
        if (st == ScalarType::UInt64 && _sat_uint<uint64_t>(value) == std::numeric_limits<uint64_t>::max())
            return _full_memset(size, opt, st, 0xff);
    }
    switch (st) {
        case ScalarType::Float:  return _full_typed<float>(size, (float)value, opt, st);
        case ScalarType::Double: return _full_typed<double>(size, (double)value, opt, st);
        case ScalarType::Int:    return _full_typed<int32_t>(size, (int32_t)value, opt, st);
        case ScalarType::Long:   return _full_typed<int64_t>(size, (int64_t)value, opt, st);
        case ScalarType::Short:  return _full_typed<int16_t>(size, (int16_t)value, opt, st);
        case ScalarType::BFloat16:return _full_bfloat16(size, value, opt);
        case ScalarType::Byte:   return _full_typed<uint8_t>(size, (uint8_t)value, opt, st);
        case ScalarType::Bool:   return _full_typed<unsigned char>(size, (unsigned char)(value!=0), opt, st);
        // unsigned integer dtypes: flex_gemm's hashmap kernels do
        //   torch::full({...}, uint{32,64}_max, torch::dtype(torch::kUInt{16,32,64}))
        // to initialise a hashmap to its empty sentinel. `value` arrives here as a
        // double (the public full() signature), and uint{32,64}_max do NOT survive
        // the round-trip through double (2^64-1 rounds UP past the type max). Use a
        // SATURATING cast: any double at/above the type's max -> exact max (the
        // sentinel the kernels rely on for "empty slot"), otherwise the plain cast.
        case ScalarType::UInt16: return _full_typed<uint16_t>(size, _sat_uint<uint16_t>(value), opt, st);
        case ScalarType::UInt32: return _full_typed<uint32_t>(size, _sat_uint<uint32_t>(value), opt, st);
        case ScalarType::UInt64: return _full_typed<uint64_t>(size, _sat_uint<uint64_t>(value), opt, st);
        default: throw std::runtime_error("jtorch::full unsupported dtype");
    }
}
Tensor ones(IntArrayRef size, TensorOptions opt) { return full(size, 1.0, opt); }

bool Tensor::is_pinned() const {
    if (!defined() || !is_cpu() || numel() == 0) return false;
    cudaPointerAttributes attributes{};
    const cudaError_t status = cudaPointerGetAttributes(&attributes, data_ptr_void());
    if (status == cudaErrorInvalidValue || status == cudaErrorNoDevice ||
        status == cudaErrorInsufficientDriver) {
        cudaGetLastError();
        return false;
    }
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    return attributes.type == cudaMemoryTypeHost;
}

Tensor from_blob(const void* data, IntArrayRef size, TensorOptions opt) {
    cudaPointerAttributes attr{};
    cudaError_t e = cudaPointerGetAttributes(&attr, data);
    bool src_dev = (e == cudaSuccess && attr.type == cudaMemoryTypeDevice);
    if (e != cudaSuccess) cudaGetLastError();
    // target follows the source location unless an explicit device is requested
    if (!opt.has_device_)
        opt = opt.device(src_dev ? Device(DeviceType::CUDA, attr.device) : Device(DeviceType::CPU));
    bool tgt_cpu = opt.device().is_cpu();
    Tensor t = empty(size, opt);
    if (!t.numel()) return t;
    int64_t nbytes = t.numel() * detail::vh_dsize(t._vh());
    void* dst = t.data_ptr_void();
    cudaMemcpyKind kind = src_dev ? (tgt_cpu ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToDevice)
                                  : (tgt_cpu ? cudaMemcpyHostToHost   : cudaMemcpyHostToDevice);
    if (kind == cudaMemcpyHostToHost) std::memcpy(dst, data, nbytes);
    else {
        cudaError_t status = cudaMemcpy(dst, data, nbytes, kind);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
    return t;
}

// --------- ATen ops (wired on first real use) -------------------------------
// argsort / cumsum are needed by libtorch-style sparse extensions such as
// flex_gemm's neighbor-map post-processing. Prefer graph-tracked Jittor CUDA ops
// so large vectors stay on-device; keep the host implementations as conservative
// fallbacks for CPU tensors, missing optional CUDA ops, or unsupported shapes.

static bool torch_ext_native_aten_enabled() {
    if (env_truthy("JITTOR_TORCH_EXT_HOST_ATEN"))
        return false;
    return !env_falsey("JITTOR_TORCH_EXT_NATIVE_ATEN");
}

static Tensor _tensor_from_varptr(jittor::VarPtr&& vp) {
    return detail::adopt(new jittor::VarHolder(std::move(vp)), true);
}

static bool use_native_sort(const Tensor& self) {
    if (!self.is_cuda() || !torch_ext_native_aten_enabled()) return false;
    switch (self.scalar_type()) {
        case ScalarType::Int:
        case ScalarType::Long:
        case ScalarType::Float:
        case ScalarType::UInt32:
        case ScalarType::UInt64:
            return true;
        default:
            return false;
    }
}

static std::vector<jittor::VarPtr> _argsort_jittor_op(
        const Tensor& self, int64_t dim, bool descending, bool stable) {
    static auto maker = jittor::get_op_info("argsort")
        .get_constructor<std::vector<jittor::VarPtr>, jittor::Var*, int, bool, jittor::NanoString, bool>();
    return maker(self._vh()->var, (int)dim, descending, to_ns(ScalarType::Long), stable);
}

static bool _cumsum_dim_supported_by_cub(const Tensor& self, int64_t dim) {
    int64_t nd = self.dim();
    if (nd == 1)
        return dim == 0 || dim == -1;
    if (nd == 2)
        return dim == 1 || dim == -1;
    return false;
}

static jittor::VarPtr make_unary(jittor::Var* src, jittor::NanoString dtype) {
    static auto maker = jittor::get_op_info("unary")
        .get_constructor<jittor::VarPtr, jittor::Var*, jittor::NanoString>();
    return maker(src, dtype);
}

Tensor detail::tensor_from_values(const void* values, int64_t n, ScalarType source, TensorOptions opt) {
    if (!opt.has_dtype_) opt = opt.dtype(source);
    if (!n) return empty({0}, opt);
    Tensor result = var_from_host_dev(values, to_nv(IntArrayRef(n)), source, factory_device(opt));
    if (opt.dtype() != source)
        result = _tensor_from_varptr(make_unary(result._vh()->var, to_ns(opt.dtype())));
    if (opt.requires_grad()) result._vh()->start_grad();
    else result._vh()->stop_grad();
    return result;
}

Tensor arange(int64_t start, int64_t end, int64_t step, TensorOptions opt) {
    if (!step || (step > 0 ? start > end : start < end))
        throw std::runtime_error("jtorch::arange invalid step or bounds");
    std::vector<int64_t> values;
    for (int64_t i = start; step > 0 ? i < end : i > end; ) {
        values.push_back(i);
        if (__builtin_add_overflow(i, step, &i)) break;
    }
    return detail::tensor_from_values(values.data(), values.size(), ScalarType::Long, opt);
}

static Tensor _cumsum_jittor_op(const Tensor& self, ScalarType out_st) {
    if (!jittor::has_op("cub_cumsum"))
        throw std::runtime_error("jtorch::cumsum native cub_cumsum op is unavailable");
    static auto make_cub_cumsum = jittor::get_op_info("cub_cumsum")
        .get_constructor<jittor::VarPtr, jittor::Var*, bool>();

    jittor::Var* src = self._vh()->var;
    jittor::VarPtr casted;
    jittor::NanoString out_ns = to_ns(out_st);
    if (src->dtype() != out_ns) {
        casted = make_unary(src, out_ns);
        src = casted;
    }
    jittor::VarPtr out = make_cub_cumsum(src, false);
    return _tensor_from_varptr(std::move(out));
}

template <typename K>
static Tensor _argsort_1d_typed(const Tensor& self, bool descending) {
    int64_t n = self.numel();
    const K* kp = self.data_ptr<K>();
    bool cuda = detail::vh_is_cuda(self._vh());
    // do the argsort on the HOST (operands are small index vectors). Synchronise
    // first so any prior write (jittor stream OR a raw <<<>>> kernel) is visible.
    if (cuda) cudaDeviceSynchronize();
    std::unique_ptr<K[]> hk(new K[n]);
    if (cuda) {
        stat_add(torch_ext_stats().host_fallback_copy_count);
        stat_add(torch_ext_stats().host_fallback_copy_bytes, n * (long long)sizeof(K));
        cudaMemcpy(hk.get(), kp, n * sizeof(K), cudaMemcpyDeviceToHost);
    } else {
        std::memcpy(hk.get(), kp, n * sizeof(K));
    }
    std::vector<int64_t> v(n); for (int64_t i = 0; i < n; ++i) v[i] = i;
    std::stable_sort(v.begin(), v.end(), [&](int64_t a, int64_t b) {
        return descending ? (hk[a] > hk[b]) : (hk[a] < hk[b]); });
    // build the result as a graph-tracked Var from the host indices, resident on
    // the same device as the input (a CUDA consumer — e.g. flex_gemm's triton
    // kernel reading `sorted_idx` — needs a device pointer, not host memory).
    return var_from_host_dev(v.data(), self._vh()->var->shape, ScalarType::Long, self.device());
}

Tensor argsort(const Tensor& self, int64_t dim, bool descending) {
    return argsort(self, false, dim, descending);
}
Tensor argsort(const Tensor& self, bool stable, int64_t dim, bool descending) {
    int64_t nd = self.dim();
    if (dim < 0) dim += nd;
    if (nd > 1 && dim != nd - 1)
        throw std::runtime_error("jtorch::argsort only supports last-dim 1-D sort");
    if (use_native_sort(self)) {
        auto outs = _argsort_jittor_op(self, dim, descending, stable);
        return _tensor_from_varptr(std::move(outs.at(0)));
    }
    switch (self.scalar_type()) {
        case ScalarType::Int:    return _argsort_1d_typed<int32_t>(self, descending);
        case ScalarType::Long:   return _argsort_1d_typed<int64_t>(self, descending);
        case ScalarType::Float:  return _argsort_1d_typed<float>(self, descending);
        case ScalarType::UInt32: return _argsort_1d_typed<uint32_t>(self, descending);
        case ScalarType::UInt64: return _argsort_1d_typed<uint64_t>(self, descending);
        default: throw std::runtime_error("jtorch::argsort unsupported dtype");
    }
}

// inclusive prefix-sum, done on the HOST (the operands here are tiny segment
// vectors). Robust against the caller's data living on jittor's stream or a raw
// <<<>>> kernel's default stream — we cudaDeviceSynchronize() first so every
// prior write (jittor-tracked or not) is visible before we read.
template <typename SRC, typename DST>
static std::unique_ptr<DST[]> _cumsum_host(const SRC* sp, int64_t n, bool cuda) {
    if (cuda) cudaDeviceSynchronize();
    std::unique_ptr<SRC[]> hi(new SRC[n]);
    if (cuda) {
        stat_add(torch_ext_stats().host_fallback_copy_count);
        stat_add(torch_ext_stats().host_fallback_copy_bytes, n * (long long)sizeof(SRC));
        cudaMemcpy(hi.get(), sp, n * sizeof(SRC), cudaMemcpyDeviceToHost);
    } else {
        std::memcpy(hi.get(), sp, n * sizeof(SRC));
    }
    std::unique_ptr<DST[]> ho(new DST[n]);
    DST acc = 0;
    for (int64_t i = 0; i < n; ++i) { acc += (DST)hi[i]; ho[i] = acc; }
    return ho;
}

Tensor cumsum(const Tensor& self, int64_t dim, ScalarType out_st) {
    int64_t nd = self.dim();
    if (dim < 0) dim += nd;
    if (nd > 1 && !(dim == 0 || dim == nd - 1))
        throw std::runtime_error("jtorch::cumsum only supports a 1-D / contiguous scan");
    bool cuda = detail::vh_is_cuda(self._vh());
    int64_t n = self.numel();
    if (cuda && torch_ext_native_aten_enabled() && _cumsum_dim_supported_by_cub(self, dim)) {
        switch (self.scalar_type()) {
            case ScalarType::Int:
            case ScalarType::Long:
            case ScalarType::Bool:
            case ScalarType::Byte:
                if (out_st == ScalarType::Int || out_st == ScalarType::Long)
                    return _cumsum_jittor_op(self, out_st);
                break;
            default:
                break;
        }
    }
    // prefix-sum on the host, then build a graph-tracked Var from the result so a
    // later .item()/.numel()/sync reads the actual values (not a re-run empty op).
#define _JT_CUMSUM_BUILD(SRC) do { \
        const SRC* sp = self.data_ptr<SRC>(); \
        if (out_st == ScalarType::Int) { \
            auto ho = _cumsum_host<SRC,int32_t>(sp, n, cuda); \
            return var_from_host_dev(ho.get(), self._vh()->var->shape, ScalarType::Int, self.device()); \
        } else if (out_st == ScalarType::Long) { \
            auto ho = _cumsum_host<SRC,int64_t>(sp, n, cuda); \
            return var_from_host_dev(ho.get(), self._vh()->var->shape, ScalarType::Long, self.device()); \
        } else throw std::runtime_error("jtorch::cumsum unsupported out dtype"); \
    } while(0)
    switch (self.scalar_type()) {
        case ScalarType::Int:  _JT_CUMSUM_BUILD(int32_t); break;
        case ScalarType::Long: _JT_CUMSUM_BUILD(int64_t); break;
        case ScalarType::Bool: _JT_CUMSUM_BUILD(unsigned char); break;
        case ScalarType::Byte: _JT_CUMSUM_BUILD(uint8_t); break;
        default: throw std::runtime_error("jtorch::cumsum unsupported in dtype");
    }
#undef _JT_CUMSUM_BUILD
    throw std::runtime_error("jtorch::cumsum unreachable");
}
Tensor cumsum(const Tensor& self, int64_t dim) { return cumsum(self, dim, self.scalar_type()); }

template <typename T>
static std::unique_ptr<T[]> _copy_to_host_typed(const Tensor& self) {
    int64_t n = self.numel();
    std::unique_ptr<T[]> h(new T[n]);
    if (n == 0) return h;
    bool cuda = detail::vh_is_cuda(self._vh());
    if (cuda) {
        stat_add(torch_ext_stats().host_fallback_copy_count);
        stat_add(torch_ext_stats().host_fallback_copy_bytes, n * (long long)sizeof(T));
        cudaDeviceSynchronize();
        cudaMemcpy(h.get(), self.data_ptr<T>(), n * sizeof(T), cudaMemcpyDeviceToHost);
    } else {
        std::memcpy(h.get(), self.data_ptr<T>(), n * sizeof(T));
    }
    return h;
}

template <typename T>
static Tensor _tensor_from_host_same_device(const T* data, const Tensor& like,
                                            const jittor::NanoVector& shape,
                                            ScalarType st) {
    return var_from_host_dev(data, shape, st, like.device());
}

template <typename T>
static std::tuple<Tensor, Tensor> _sort_1d_typed(const Tensor& self, bool descending) {
    int64_t n = self.numel();
    auto h = _copy_to_host_typed<T>(self);
    std::vector<int64_t> idx(n);
    for (int64_t i = 0; i < n; ++i) idx[i] = i;
    std::stable_sort(idx.begin(), idx.end(), [&](int64_t a, int64_t b) {
        return descending ? (h[a] > h[b]) : (h[a] < h[b]);
    });
    std::unique_ptr<T[]> vals(new T[n]);
    for (int64_t i = 0; i < n; ++i) vals[i] = h[idx[i]];
    jittor::NanoVector sh = self._vh()->var->shape;
    Tensor out_vals = _tensor_from_host_same_device(vals.get(), self, sh, self.scalar_type());
    Tensor out_idx = _tensor_from_host_same_device(idx.data(), self, sh, ScalarType::Long);
    return std::make_tuple(out_vals, out_idx);
}

std::tuple<Tensor, Tensor> sort(const Tensor& self, int64_t dim, bool descending) {
    return sort(self, nullopt, dim, descending);
}
std::tuple<Tensor, Tensor> sort(const Tensor& self, optional<bool> stable, int64_t dim, bool descending) {
    if (self.dim() > 1 && !(dim == -1 || dim == self.dim() - 1))
        throw std::runtime_error("jtorch::sort only supports last-dim 1-D sort");
    if (use_native_sort(self)) {
        auto outs = _argsort_jittor_op(self, dim, descending, stable.value_or(false));
        // Jittor returns indices first, ATen returns values first.
        return {_tensor_from_varptr(std::move(outs.at(1))), _tensor_from_varptr(std::move(outs.at(0)))};
    }
    switch (self.scalar_type()) {
        case ScalarType::Byte:   return _sort_1d_typed<uint8_t>(self, descending);
        case ScalarType::Char:   return _sort_1d_typed<int8_t>(self, descending);
        case ScalarType::Short:  return _sort_1d_typed<int16_t>(self, descending);
        case ScalarType::Int:    return _sort_1d_typed<int32_t>(self, descending);
        case ScalarType::Long:   return _sort_1d_typed<int64_t>(self, descending);
        case ScalarType::Float:  return _sort_1d_typed<float>(self, descending);
        case ScalarType::Double: return _sort_1d_typed<double>(self, descending);
        case ScalarType::UInt16: return _sort_1d_typed<uint16_t>(self, descending);
        case ScalarType::UInt32: return _sort_1d_typed<uint32_t>(self, descending);
        case ScalarType::UInt64: return _sort_1d_typed<uint64_t>(self, descending);
        default: throw std::runtime_error("jtorch::sort unsupported dtype");
    }
}

template <typename T, typename IDX>
static Tensor _index_select_typed(const Tensor& self, int64_t dim, const Tensor& index) {
    std::vector<int64_t> in_shape;
    detail::vh_shape(self._vh(), in_shape);
    int64_t nd = (int64_t)in_shape.size();
    if (nd == 0)
        throw std::runtime_error("jtorch::index_select cannot index a scalar");
    if (dim < 0) dim += nd;
    if (dim < 0 || dim >= nd)
        throw std::runtime_error("jtorch::index_select dim out of range");
    int64_t nidx = index.numel();
    int64_t outer = 1, inner = 1;
    for (int64_t i = 0; i < dim; ++i) outer *= in_shape[i];
    for (int64_t i = dim + 1; i < nd; ++i) inner *= in_shape[i];
    int64_t dim_size = in_shape[dim];
    auto hsrc = _copy_to_host_typed<T>(self);
    auto hidx = _copy_to_host_typed<IDX>(index);
    int64_t out_numel = outer * nidx * inner;
    std::unique_ptr<T[]> out(new T[out_numel]);
    for (int64_t o = 0; o < outer; ++o) {
        for (int64_t i = 0; i < nidx; ++i) {
            int64_t j = (int64_t)hidx[i];
            if (j < 0) j += dim_size;
            if (j < 0 || j >= dim_size)
                throw std::runtime_error("jtorch::index_select index out of range");
            const T* src = hsrc.get() + (o * dim_size + j) * inner;
            T* dst = out.get() + (o * nidx + i) * inner;
            std::memcpy(dst, src, inner * sizeof(T));
        }
    }
    in_shape[dim] = nidx;
    return _tensor_from_host_same_device(out.get(), self, to_nv(in_shape), self.scalar_type());
}

template <typename T>
static Tensor _index_select_dispatch_index(const Tensor& self, int64_t dim, const Tensor& index) {
    switch (index.scalar_type()) {
        case ScalarType::Int:  return _index_select_typed<T, int32_t>(self, dim, index);
        case ScalarType::Long: return _index_select_typed<T, int64_t>(self, dim, index);
        default: throw std::runtime_error("jtorch::index_select index must be int32/int64");
    }
}

Tensor index_select(const Tensor& self, int64_t dim, const Tensor& index) {
    int64_t nd = self.dim();
    if (dim < 0) dim += nd;
    switch (self.scalar_type()) {
        case ScalarType::Byte:   return _index_select_dispatch_index<uint8_t>(self, dim, index);
        case ScalarType::Char:   return _index_select_dispatch_index<int8_t>(self, dim, index);
        case ScalarType::Short:  return _index_select_dispatch_index<int16_t>(self, dim, index);
        case ScalarType::Int:    return _index_select_dispatch_index<int32_t>(self, dim, index);
        case ScalarType::Long:   return _index_select_dispatch_index<int64_t>(self, dim, index);
        case ScalarType::Float:  return _index_select_dispatch_index<float>(self, dim, index);
        case ScalarType::Double: return _index_select_dispatch_index<double>(self, dim, index);
        case ScalarType::UInt16: return _index_select_dispatch_index<uint16_t>(self, dim, index);
        case ScalarType::UInt32: return _index_select_dispatch_index<uint32_t>(self, dim, index);
        case ScalarType::UInt64: return _index_select_dispatch_index<uint64_t>(self, dim, index);
        default: throw std::runtime_error("jtorch::index_select unsupported dtype");
    }
}

template <typename T>
static std::tuple<Tensor, Tensor> _unique_typed(const Tensor& self, bool sorted, bool return_inverse) {
    int64_t n = self.numel();
    auto h = _copy_to_host_typed<T>(self);
    std::vector<T> vals;
    vals.reserve(n);
    std::vector<int64_t> inv(n, 0);
    std::map<T, int64_t> seen;
    for (int64_t i = 0; i < n; ++i) {
        auto it = seen.find(h[i]);
        if (it == seen.end()) {
            int64_t pos = (int64_t)vals.size();
            seen[h[i]] = pos;
            vals.push_back(h[i]);
            inv[i] = pos;
        } else {
            inv[i] = it->second;
        }
    }
    if (sorted) {
        std::vector<T> sorted_vals = vals;
        std::sort(sorted_vals.begin(), sorted_vals.end());
        if (return_inverse) {
            std::map<T, int64_t> new_pos;
            for (int64_t i = 0; i < (int64_t)sorted_vals.size(); ++i)
                new_pos[sorted_vals[i]] = i;
            for (int64_t i = 0; i < n; ++i)
                inv[i] = new_pos[h[i]];
        }
        vals.swap(sorted_vals);
    }
    jittor::NanoVector vsh;
    vsh.push_back((int64_t)vals.size());
    jittor::NanoVector ish;
    ish.push_back(n);
    Tensor unique = _tensor_from_host_same_device(vals.data(), self, vsh, self.scalar_type());
    Tensor inverse = _tensor_from_host_same_device(inv.data(), self, ish, ScalarType::Long);
    return std::make_tuple(unique, inverse);
}

std::tuple<Tensor, Tensor> _unique(const Tensor& self, bool sorted, bool return_inverse) {
    switch (self.scalar_type()) {
        case ScalarType::Byte:   return _unique_typed<uint8_t>(self, sorted, return_inverse);
        case ScalarType::Char:   return _unique_typed<int8_t>(self, sorted, return_inverse);
        case ScalarType::Short:  return _unique_typed<int16_t>(self, sorted, return_inverse);
        case ScalarType::Int:    return _unique_typed<int32_t>(self, sorted, return_inverse);
        case ScalarType::Long:   return _unique_typed<int64_t>(self, sorted, return_inverse);
        case ScalarType::Float:  return _unique_typed<float>(self, sorted, return_inverse);
        case ScalarType::Double: return _unique_typed<double>(self, sorted, return_inverse);
        case ScalarType::UInt16: return _unique_typed<uint16_t>(self, sorted, return_inverse);
        case ScalarType::UInt32: return _unique_typed<uint32_t>(self, sorted, return_inverse);
        case ScalarType::UInt64: return _unique_typed<uint64_t>(self, sorted, return_inverse);
        default: throw std::runtime_error("jtorch::_unique unsupported dtype");
    }
}

template <typename T>
static Tensor _masked_select_typed(const Tensor& self, const Tensor& mask) {
    if (self.numel() != mask.numel())
        throw std::runtime_error("jtorch::masked_select requires same numel mask");
    auto h = _copy_to_host_typed<T>(self);
    auto m = _copy_to_host_typed<unsigned char>(mask);
    std::vector<T> out;
    out.reserve(self.numel());
    for (int64_t i = 0; i < self.numel(); ++i)
        if (m[i]) out.push_back(h[i]);
    jittor::NanoVector sh;
    sh.push_back((int64_t)out.size());
    return _tensor_from_host_same_device(out.data(), self, sh, self.scalar_type());
}

template <typename T>
static Tensor _ne_tensor_typed(const Tensor& self, const Tensor& other) {
    if (self.numel() != other.numel())
        throw std::runtime_error("jtorch::ne requires equal numel tensors");
    auto a = _copy_to_host_typed<T>(self);
    auto b = _copy_to_host_typed<T>(other);
    std::unique_ptr<unsigned char[]> out(new unsigned char[self.numel()]);
    for (int64_t i = 0; i < self.numel(); ++i)
        out[i] = (unsigned char)(a[i] != b[i]);
    return _tensor_from_host_same_device(out.get(), self, self._vh()->var->shape, ScalarType::Bool);
}

template <typename T>
static Tensor _ne_scalar_typed(const Tensor& self, double other) {
    auto a = _copy_to_host_typed<T>(self);
    T v = (T)other;
    std::unique_ptr<unsigned char[]> out(new unsigned char[self.numel()]);
    for (int64_t i = 0; i < self.numel(); ++i)
        out[i] = (unsigned char)(a[i] != v);
    return _tensor_from_host_same_device(out.get(), self, self._vh()->var->shape, ScalarType::Bool);
}

// --------- Tensor method-form ops (wired on first real use) -----------------
Tensor Tensor::cumsum(int64_t dim) const { return jtorch::cumsum(*this, dim); }
std::tuple<Tensor, Tensor> Tensor::sort(int64_t dim, bool descending) const {
    return jtorch::sort(*this, dim, descending);
}
std::tuple<Tensor, Tensor> Tensor::sort(optional<bool> stable, int64_t dim, bool descending) const {
    return jtorch::sort(*this, stable, dim, descending);
}
Tensor Tensor::argsort(int64_t dim, bool descending) const {
    return jtorch::argsort(*this, dim, descending);
}
Tensor Tensor::argsort(bool stable, int64_t dim, bool descending) const {
    return jtorch::argsort(*this, stable, dim, descending);
}
Tensor Tensor::masked_select(const Tensor& mask) const {
    if (mask.scalar_type() != ScalarType::Bool && mask.scalar_type() != ScalarType::Byte)
        throw std::runtime_error("jtorch::masked_select mask must be bool/uint8");
    switch (scalar_type()) {
        case ScalarType::Byte:   return _masked_select_typed<uint8_t>(*this, mask);
        case ScalarType::Char:   return _masked_select_typed<int8_t>(*this, mask);
        case ScalarType::Short:  return _masked_select_typed<int16_t>(*this, mask);
        case ScalarType::Int:    return _masked_select_typed<int32_t>(*this, mask);
        case ScalarType::Long:   return _masked_select_typed<int64_t>(*this, mask);
        case ScalarType::Float:  return _masked_select_typed<float>(*this, mask);
        case ScalarType::Double: return _masked_select_typed<double>(*this, mask);
        case ScalarType::UInt16: return _masked_select_typed<uint16_t>(*this, mask);
        case ScalarType::UInt32: return _masked_select_typed<uint32_t>(*this, mask);
        case ScalarType::UInt64: return _masked_select_typed<uint64_t>(*this, mask);
        default: throw std::runtime_error("jtorch::masked_select unsupported dtype");
    }
}
Tensor Tensor::ne(const Tensor& other) const {
    if (scalar_type() != other.scalar_type())
        throw std::runtime_error("jtorch::ne currently requires equal dtype tensors");
    switch (scalar_type()) {
        case ScalarType::Byte:   return _ne_tensor_typed<uint8_t>(*this, other);
        case ScalarType::Char:   return _ne_tensor_typed<int8_t>(*this, other);
        case ScalarType::Short:  return _ne_tensor_typed<int16_t>(*this, other);
        case ScalarType::Int:    return _ne_tensor_typed<int32_t>(*this, other);
        case ScalarType::Long:   return _ne_tensor_typed<int64_t>(*this, other);
        case ScalarType::Float:  return _ne_tensor_typed<float>(*this, other);
        case ScalarType::Double: return _ne_tensor_typed<double>(*this, other);
        case ScalarType::UInt16: return _ne_tensor_typed<uint16_t>(*this, other);
        case ScalarType::UInt32: return _ne_tensor_typed<uint32_t>(*this, other);
        case ScalarType::UInt64: return _ne_tensor_typed<uint64_t>(*this, other);
        default: throw std::runtime_error("jtorch::ne unsupported dtype");
    }
}
Tensor Tensor::ne_scalar(double other) const {
    switch (scalar_type()) {
        case ScalarType::Byte:   return _ne_scalar_typed<uint8_t>(*this, other);
        case ScalarType::Char:   return _ne_scalar_typed<int8_t>(*this, other);
        case ScalarType::Short:  return _ne_scalar_typed<int16_t>(*this, other);
        case ScalarType::Int:    return _ne_scalar_typed<int32_t>(*this, other);
        case ScalarType::Long:   return _ne_scalar_typed<int64_t>(*this, other);
        case ScalarType::Float:  return _ne_scalar_typed<float>(*this, other);
        case ScalarType::Double: return _ne_scalar_typed<double>(*this, other);
        case ScalarType::UInt16: return _ne_scalar_typed<uint16_t>(*this, other);
        case ScalarType::UInt32: return _ne_scalar_typed<uint32_t>(*this, other);
        case ScalarType::UInt64: return _ne_scalar_typed<uint64_t>(*this, other);
        default: throw std::runtime_error("jtorch::ne_scalar unsupported dtype");
    }
}

template <typename T, typename Acc>
__device__ __forceinline__ Acc _sum_load(const T& v) { return static_cast<Acc>(v); }
template <>
__device__ __forceinline__ float _sum_load<__half, float>(const __half& v) { return __half2float(v); }
template <>
__device__ __forceinline__ float _sum_load<__nv_bfloat16, float>(const __nv_bfloat16& v) { return __bfloat162float(v); }

template <typename T, typename Acc>
__device__ __forceinline__ T _sum_store(Acc v) { return static_cast<T>(v); }
template <>
__device__ __forceinline__ __half _sum_store<__half, float>(float v) { return __float2half(v); }
template <>
__device__ __forceinline__ __nv_bfloat16 _sum_store<__nv_bfloat16, float>(float v) { return __float2bfloat16(v); }

template <typename T, typename Acc>
__global__ void _sum_contiguous_kernel(const T* __restrict__ src, T* __restrict__ dst,
                                       int64_t out_numel, int64_t reduce_len, int64_t inner) {
    int64_t stride = (int64_t)blockDim.x * (int64_t)gridDim.x;
    for (int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
         idx < out_numel; idx += stride) {
        int64_t o = idx / inner;
        int64_t j = idx - o * inner;
        const T* base = src + (o * reduce_len) * inner + j;
        Acc acc = static_cast<Acc>(0);
        for (int64_t r = 0; r < reduce_len; ++r)
            acc += _sum_load<T, Acc>(base[r * inner]);
        dst[idx] = _sum_store<T, Acc>(acc);
    }
}

template <typename T, typename Acc>
static inline Acc _sum_load_host(const T& v) { return static_cast<Acc>(v); }
template <>
inline float _sum_load_host<__half, float>(const __half& v) { return __half2float(v); }
template <>
inline float _sum_load_host<__nv_bfloat16, float>(const __nv_bfloat16& v) { return __bfloat162float(v); }

template <typename T, typename Acc>
static inline T _sum_store_host(Acc v) { return static_cast<T>(v); }
template <>
inline __half _sum_store_host<__half, float>(float v) { return __float2half(v); }
template <>
inline __nv_bfloat16 _sum_store_host<__nv_bfloat16, float>(float v) { return __float2bfloat16(v); }

template <typename T, typename Acc>
static void _sum_contiguous_run(Tensor& out, const Tensor& self,
                                int64_t outer, int64_t reduce_len, int64_t inner, bool cuda) {
    int64_t out_numel = outer * inner;
    if (out_numel == 0) return;
    if (reduce_len == 0) {
        out.zero_();
        return;
    }
    const T* src = self.data_ptr<T>();
    T* dst = out.data_ptr<T>();
    if (cuda) {
        int threads = 256;
        int64_t blocks64 = (out_numel + threads - 1) / threads;
        int blocks = (int)(blocks64 > 65535 ? 65535 : blocks64);
        _sum_contiguous_kernel<T, Acc><<<blocks, threads>>>(src, dst, out_numel, reduce_len, inner);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
            throw std::runtime_error(std::string("jtorch::sum_out kernel failed: ") + cudaGetErrorString(err));
    } else {
        for (int64_t o = 0; o < outer; ++o) {
            for (int64_t j = 0; j < inner; ++j) {
                const T* base = src + (o * reduce_len) * inner + j;
                Acc acc = static_cast<Acc>(0);
                for (int64_t r = 0; r < reduce_len; ++r)
                    acc += _sum_load_host<T, Acc>(base[r * inner]);
                dst[o * inner + j] = _sum_store_host<T, Acc>(acc);
            }
        }
    }
}

static void _sum_out_contiguous_block(Tensor& out, const Tensor& self,
                                      int64_t outer, int64_t reduce_len, int64_t inner) {
    bool src_cuda = detail::vh_is_cuda(self._vh());
    if (self.scalar_type() != out.scalar_type())
        throw std::runtime_error("jtorch::sum_out requires matching input and output dtypes");
    switch (self.scalar_type()) {
        case ScalarType::Half:     _sum_contiguous_run<__half, float>(out, self, outer, reduce_len, inner, src_cuda); return;
        case ScalarType::BFloat16: _sum_contiguous_run<__nv_bfloat16, float>(out, self, outer, reduce_len, inner, src_cuda); return;
        case ScalarType::Float:    _sum_contiguous_run<float, float>(out, self, outer, reduce_len, inner, src_cuda); return;
        case ScalarType::Double:   _sum_contiguous_run<double, double>(out, self, outer, reduce_len, inner, src_cuda); return;
        case ScalarType::Int:      _sum_contiguous_run<int32_t, int64_t>(out, self, outer, reduce_len, inner, src_cuda); return;
        case ScalarType::Long:     _sum_contiguous_run<int64_t, int64_t>(out, self, outer, reduce_len, inner, src_cuda); return;
        default: throw std::runtime_error("jtorch::sum_out unsupported dtype");
    }
}

void sum_out(Tensor& out, const Tensor& self, IntArrayRef dim) {
    if (!(self.device() == out.device()))
        throw std::runtime_error("jtorch::sum_out requires input and output on the same device");
    c10::cuda::CUDAGuard guard(self.device());
    std::vector<int64_t> cur_shape;
    detail::vh_shape(self._vh(), cur_shape);
    int64_t nd = (int64_t)cur_shape.size();
    std::vector<bool> reduced(nd, false);
    if (dim.v.empty()) {
        std::fill(reduced.begin(), reduced.end(), true);
    } else {
        for (int64_t d : dim.v) {
            if (d < 0) d += nd;
            if (d < 0 || d >= nd)
                throw std::runtime_error("jtorch::sum_out dim out of range");
            reduced[d] = true;
        }
    }
    int64_t expected_out_numel = 1;
    for (int64_t i = 0; i < nd; ++i)
        if (!reduced[i]) expected_out_numel *= cur_shape[i];
    if (out.numel() != expected_out_numel)
        throw std::runtime_error("jtorch::sum_out output numel does not match reduced shape");
    std::vector<std::pair<int64_t, int64_t>> ranges;
    for (int64_t i = 0; i < nd; ) {
        if (!reduced[i]) { ++i; continue; }
        int64_t j = i;
        while (j + 1 < nd && reduced[j + 1]) ++j;
        ranges.emplace_back(i, j);
        i = j + 1;
    }
    if (ranges.empty()) {
        int64_t nbytes = out.numel() * detail::vh_dsize(out._vh());
        if (nbytes > 0) {
            if (detail::vh_is_cuda(out._vh()))
                cudaMemcpy(out.data_ptr_void(), self.data_ptr_void(), nbytes, cudaMemcpyDeviceToDevice);
            else
                std::memcpy(out.data_ptr_void(), self.data_ptr_void(), nbytes);
        }
        return;
    }
    // Reduce contiguous dimension blocks from right to left; the final block writes directly to out.
    Tensor current = self;
    for (int64_t idx = (int64_t)ranges.size() - 1; idx >= 0; --idx) {
        int64_t start = ranges[idx].first;
        int64_t end = ranges[idx].second;
        int64_t outer = 1, reduce_len = 1, inner = 1;
        for (int64_t i = 0; i < start; ++i) outer *= cur_shape[i];
        for (int64_t i = start; i <= end; ++i) reduce_len *= cur_shape[i];
        for (int64_t i = end + 1; i < (int64_t)cur_shape.size(); ++i) inner *= cur_shape[i];
        if (idx == 0) {
            _sum_out_contiguous_block(out, current, outer, reduce_len, inner);
        } else {
            std::vector<int64_t> next_shape;
            for (int64_t i = 0; i < start; ++i) next_shape.push_back(cur_shape[i]);
            for (int64_t i = end + 1; i < (int64_t)cur_shape.size(); ++i) next_shape.push_back(cur_shape[i]);
            Tensor tmp = empty(IntArrayRef(next_shape), current.options());
            _sum_out_contiguous_block(tmp, current, outer, reduce_len, inner);
            current = std::move(tmp);
            cur_shape = std::move(next_shape);
        }
    }
}

} // namespace jtorch

size_t torch::elementSize(jtorch::ScalarType scalar) {
    using jtorch::ScalarType;
    switch (scalar) {
        case ScalarType::ComplexHalf: return 4;
        case ScalarType::ComplexFloat: return 8;
        case ScalarType::ComplexDouble: return 16;
        default: break;
    }
    auto width = jtorch::scalar_size(scalar);
    if (!width) throw std::runtime_error("elementSize requires a defined scalar type");
    return static_cast<size_t>(width);
}
