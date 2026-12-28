#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include "ops/composite/indexed_storage_write_op.h"
#include "core/var.h"
#include "runtime/async_exec.h"
#include "runtime/device.h"
#include "runtime/backend.h"
#include "runtime/graph_capture.h"
#include "ops/op_register.h"
#include "ops/composite/indexed_storage_write_cuda.h"
namespace jittor {
#ifndef JIT
DECLARE_RUNTIME_FLAG(bool, no_grad);
static std::atomic<uint64> next_indexed_storage_mutation_id{1};
// The generated factory registers edges from the caller's indices after construction.
IndexedStorageWriteOp::IndexedStorageWriteOp(Var* storage_root, Var* x, Var* values,
        vector<Var*>&& indices, NanoVector axes, bool strict_bounds)
    : x(x), values(values), storage_root(storage_root), indices(indices), axes(axes),
      mutation_id(next_indexed_storage_mutation_id.fetch_add(1, std::memory_order_relaxed)),
      strict_bounds(strict_bounds) {
    const BackendId x_be = construction_target_backend(x);
    USER_CHECK(x_be == BackendId::Cuda || x_be == BackendId::Rocm || x_be == BackendId::Acl)
        << "Accelerator storage write required";
    USER_CHECK(runtime_flag_no_grad()) << "indexed storage writes require no_grad";
    USER_CHECK((x->dtype() == ns_float32 || x->dtype() == ns_bfloat16 || x->dtype() == ns_float16)
        && values->dtype() == x->dtype());
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, storage_root->dtype());
}

void IndexedStorageWriteOp::infer_shape() {
    int rank=x->shape.size();
    bool single_axis = (indices.size() == 1 && axes.size() == 1 && axes[0] > 0);
    USER_CHECK(rank>0 && rank<=16 && indices.size()>0 && indices.size()==axes.size()
        && axes[0] < rank && (axes[0]==0 || single_axis));
    USER_CHECK(values->dtype()==x->dtype() && values->is_contiguous());
    int nfree=rank-indices.size();
    USER_CHECK(values->shape.size()==nfree+1);
    int64 rows=indices[0]->num;
    if (single_axis) {
        USER_CHECK(values->shape[axes[0]]==rows);
    } else {
        USER_CHECK(values->shape[0]==rows);
    }
    bool indexed[16]{};
    for (int i=0;i<(int)indices.size();++i) {
        int a=axes[i];
        USER_CHECK(a>=0 && a<rank && !indexed[a] && (i==0 || axes[i-1]<a));
        indexed[a]=true;
        USER_CHECK(indices[i]->shape.size()==1 && indices[i]->num==rows && indices[i]->is_contiguous());
        USER_CHECK(indices[i]->dtype()==ns_int32 || indices[i]->dtype()==ns_int64);
    }
    int v=1;
    std::pair<int64,int64> layout[16];
    int nlayout = 0;
    for (int i=0;i<rank;++i) {
        USER_CHECK(x->storage_stride(i)>=0);
        if (!indexed[i]) {
            int src_dim = single_axis ? i : v++;
            USER_CHECK(values->shape[src_dim]==x->shape[i]);
        }
        if (x->shape[i]>1) layout[nlayout++] = {x->storage_stride(i), x->shape[i]};
    }
    std::sort(layout, layout + nlayout);
    int64 extent=1;
    for (int i = 0; i < nlayout; ++i) {
        const auto& d = layout[i];
        USER_CHECK(d.first >= extent && d.first <= INT64_MAX / d.second)
            << "overlapping or overflowing destination";
        extent = d.first * d.second;
    }
    out->set_shape(storage_root->shape);out->storage_strides=storage_root->storage_strides;out->share_with(storage_root);
    if (!ordered) {ordered=true;order_after_readers(this,{x});}
}
void IndexedStorageWriteOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    USER_CHECK(execution_backend() == BackendId::Cuda)
        << "Precompiled indexed storage write requires CUDA backend";
    IndexedStorageLayout layout{};
    layout.strict_bounds = strict_bounds;
    layout.rank = static_cast<int>(x->shape.size());
    layout.nindex = static_cast<int>(indices.size());
    layout.count = values->num;
    layout.src_axis = (indices.size() == 1) ? axes[0] : -1;
    uintptr_t begin = reinterpret_cast<uintptr_t>(x->mem_ptr);
    const auto span = x->storage_span_bytes();
    USER_CHECK(span >= 0) << "invalid destination span";
    auto disjoint = [&](Var* value) {
        auto p = reinterpret_cast<uintptr_t>(value->mem_ptr);
        return p < begin ? begin - p >= uintptr_t(value->size) : p - begin >= uintptr_t(span);
    };
    USER_CHECK(disjoint(values)) << "indexed storage write requires a non-overlapping RHS";
    for (int i = 0; i < layout.rank; ++i) {
        layout.shape[i] = x->shape[i];
        layout.stride[i] = x->storage_stride(i);
    }
    for (int i = 0; i < layout.nindex; ++i) {
        USER_CHECK(disjoint(indices[i])) << "indexed storage write requires non-overlapping indices";
        layout.axes[i] = axes[i];
        layout.indices[i] = indices[i]->mem_ptr;
        layout.is64[i] = indices[i]->dtype() == ns_int64;
    }
    layout.row_size = 1;
    for (int d = 0; d < layout.rank; ++d) {
        bool indexed = false;
        for (int i = 0; i < layout.nindex; ++i) indexed |= (layout.axes[i] == d);
        if (!indexed) {
            layout.free_axes[layout.nfree++] = d;
            layout.row_size *= x->shape[d];
        }
    }
    if (layout.src_axis >= 0) {
        const int ax = layout.src_axis;
        int64 outer = 1, inner = 1;
        for (int d = 0; d < ax; ++d) outer *= layout.shape[d];
        for (int d = ax + 1; d < layout.rank; ++d) inner *= layout.shape[d];
        layout.outer_size = outer;
        layout.inner_size = inner;
        layout.index_rows = indices[0]->num;
        bool contig = true;
        int64 expected_stride = 1;
        for (int d = layout.rank - 1; d >= 0; --d) {
            if (layout.shape[d] > 1 && layout.stride[d] != expected_stride) {
                contig = false;
                break;
            }
            expected_stride *= layout.shape[d];
        }
        layout.dst_contig = contig ? 1 : 0;
    }
    if (!graph_capture_active()) {
        auto x_sv = x->storage_version_token();
        x_sv->value.fetch_add(1, std::memory_order_acq_rel);
        if (storage_root && storage_root != x) {
            auto root_sv = storage_root->storage_version_token();
            if (root_sv != x_sv)
                root_sv->value.fetch_add(1, std::memory_order_acq_rel);
        }
        std::unique_lock<GraphMutationMutex> graph_lock(
            graph_mutation_mutex(), std::defer_lock);
        if (async_exec_inflight.load(std::memory_order_acquire) != 0)
            graph_lock.lock();
        x->note_autograd_alias_mutation(storage_root);
    } else {
        graph_record_mutated_storage(mutation_id, x);
        if (storage_root && storage_root != x)
            graph_record_mutated_storage(mutation_id, storage_root);
    }
    if (layout.count > 0) {
        const int dev = (x->allocator && x->allocator->is_cuda())
            ? x->allocator->device()
            : (x->device_id >= 0 ? x->device_id : current_device());
        CHECK(backend_indexed_storage_write(
            x->ptr<void>(), values->ptr<void>(), Device{BackendId::Cuda, dev},
            static_cast<size_t>(x->dsize()), layout, device_index_fault()));
    }
#else
    USER_ERROR << "CUDA indexed storage write required";
#endif
}

void IndexedStorageWriteOp::jit_prepare(JK& jk) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (execution_backend() == BackendId::Cuda
            && backend_ops(BackendId::Cuda).indexed_storage_write != nullptr) {
        return;
    }
#endif
    jk << "«T:" << x->dtype() << "«N=" << indices.size()
       << "«SA=" << ((indices.size() == 1 && axes[0] > 0) ? 1 : 0);
}
#else
#ifdef JIT_cuda
void IndexedStorageWriteOp::jit_run() {
    IndexedStorageLayout layout{};
    layout.rank=x->shape.size();layout.nindex=indices.size();layout.count=values->num;
    layout.strict_bounds = strict_bounds;
    layout.src_axis = (indices.size() == 1 && axes[0] > 0) ? axes[0] : -1;
    uintptr_t begin=reinterpret_cast<uintptr_t>(x->mem_ptr);
    uintptr_t end=begin+x->storage_span_bytes();
    auto disjoint=[&](Var* value) {
        auto p=reinterpret_cast<uintptr_t>(value->mem_ptr);
        return p+value->storage_span_bytes()<=begin || p>=end;
    };
    USER_CHECK(disjoint(values)) << "indexed storage write requires a non-overlapping RHS";
    for (int i=0;i<layout.rank;++i) {layout.shape[i]=x->shape[i];layout.stride[i]=x->storage_stride(i);}
    for (int i=0;i<layout.nindex;++i) {
        USER_CHECK(disjoint(indices[i])) << "indexed storage write requires non-overlapping indices";
        layout.axes[i]=axes[i];layout.indices[i]=indices[i]->mem_ptr;layout.is64[i]=indices[i]->dtype()==ns_int64;
    }
    layout.row_size=1;
    for (int d=0;d<layout.rank;++d) {
        bool indexed=false;
        for (int i=0;i<layout.nindex;++i) indexed|=layout.axes[i]==d;
        if (!indexed) {layout.free_axes[layout.nfree++]=d;layout.row_size*=x->shape[d];}
    }
    int64 launch_work = layout.count;
    if (layout.src_axis >= 0) {
        const int ax = layout.src_axis;
        int64 outer = 1, inner = 1;
        for (int d = 0; d < ax; ++d) outer *= layout.shape[d];
        for (int d = ax + 1; d < layout.rank; ++d) inner *= layout.shape[d];
        layout.outer_size = outer;
        layout.inner_size = inner;
        layout.index_rows = indices[0]->num;
        bool contig = true;
        int64 expected_stride = 1;
        for (int d = layout.rank - 1; d >= 0; --d) {
            if (layout.shape[d] > 1 && layout.stride[d] != expected_stride) {
                contig = false;
                break;
            }
            expected_stride *= layout.shape[d];
        }
        layout.dst_contig = contig ? 1 : 0;
        constexpr int64 VEC = 16 / (int64)sizeof(T);
        if (contig && VEC > 1 && (inner % VEC) == 0 &&
            (((uintptr_t)x->mem_ptr | (uintptr_t)values->mem_ptr) & 15u) == 0) {
            launch_work = outer * layout.index_rows * (inner / VEC);
        }
    }
    if (!graph_capture_active()) {
        // Deduplicate shared storage-version tokens when storage_root != x
        // (e.g., view write where Var::share_with() shares one token) so a
        // single write increments the logical storage version once, matching
        // graph_capture.cc replay semantics.
        auto x_sv = x->storage_version_token();
        x_sv->value.fetch_add(1, std::memory_order_relaxed);
        if (storage_root && storage_root != x) {
            auto root_sv = storage_root->storage_version_token();
            if (root_sv != x_sv)
                root_sv->value.fetch_add(1, std::memory_order_relaxed);
        }
        // Under async_execution=1, jit_run() executes on the async worker with
        // graph_mutation_mutex() suspended (exec_runner.cc:loop_unlocked).
        // graph_mutation_mutex() is the synchronization contract protecting both
        // autograd_alias shared_ptr publication and *version updates between the
        // worker and main-thread bindings (GraphEntryScope).
        std::unique_lock<GraphMutationMutex> graph_lock(
            graph_mutation_mutex(), std::defer_lock);
        if (async_exec_inflight.load(std::memory_order_acquire) != 0)
            graph_lock.lock();
        x->note_autograd_alias_mutation(storage_root);
    } else {
        graph_record_mutated_storage(mutation_id, x);
        if (storage_root && storage_root != x)
            graph_record_mutated_storage(mutation_id, storage_root);
    }
    if (launch_work) ::jittor::indexed_storage_write_cuda<T><<<std::min<int64>((launch_work+255)/256,4096),256>>>(
        x->ptr<T>(),values->ptr<T>(),layout,device_index_fault());
}
#else
void IndexedStorageWriteOp::jit_run() {USER_ERROR << "CUDA or HIP storage write required";}
#endif
#endif
}
