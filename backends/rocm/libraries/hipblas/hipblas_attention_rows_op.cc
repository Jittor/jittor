#include "hipblas_attention_rows_op.h"
#include "hipblas_wrapper.h"
#include "sdpa_math.h"
#include "core/executor.h"
#include "core/var.h"
#include "mem/allocator.h"
#include "runtime/backend.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <hip/hip_runtime.h>
#include <cstring>
#include <map>


namespace jittor {
namespace {
constexpr int workspace_elements = (32 << 20) / sizeof(float);

bool is_gfx928_wave64(int device) {
    static thread_local std::map<int, bool> eligible_devices;
    auto found = eligible_devices.find(device);
    if (found != eligible_devices.end()) return found->second;
    hipDeviceProp_t properties{};
    CHECK(hipGetDeviceProperties(&properties, device)==hipSuccess);
    const bool eligible = properties.warpSize == 64
        && std::strncmp(properties.gcnArchName, "gfx928", 6)==0;
    eligible_devices.emplace(device, eligible);
    return eligible;
}

void probability_product(int device, const float* scores, const float* values,
                         float* scratch, float* output, int heads, int queries,
                         int keys, int channels, hipStream_t stream,
                         void* cast_output = nullptr, SdpaStorage dtype = SdpaStorage::Float32) {
    if (!scratch) {
        hipblas_sgemm_policy(device,HIPBLAS_OP_N,HIPBLAS_OP_N,channels,queries,keys,
            values,channels,scores,keys,output,channels,false,
            int64(keys)*channels,int64(queries)*keys,int64(queries)*channels,heads);
        return;
    }
    // Both inputs, the products, and the accumulated output retain their
    // FP32 storage and GEMM policy. Transpose only the physical result.
    hipblas_sgemm_policy(device,HIPBLAS_OP_T,HIPBLAS_OP_T,queries,channels,keys,
        scores,keys,values,channels,scratch,queries,false,
        int64(queries)*keys,int64(keys)*channels,int64(queries)*channels,heads);
    auto status = cast_output
        ? hip_sdpa_transpose_cast_output(scratch,cast_output,heads,queries,channels,dtype,stream)
        : hip_sdpa_transpose_training_output(scratch,output,heads,queries,channels,stream);
    CHECK(status==hipSuccess) << "HIP training attention transpose: " << hipGetErrorString(status);
}

bool narrow(Var* x) { return x->dtype()==ns_float16 || x->dtype()==ns_bfloat16; }
SdpaStorage storage(Var* x) {
    return x->dtype()==ns_float16 ? SdpaStorage::Float16 :
        x->dtype()==ns_bfloat16 ? SdpaStorage::BFloat16 : SdpaStorage::Float32;
}
TrainingPackOperand operand(Var* x,float* output,float scale) {
    return {x->ptr<void>(),output,x->storage_stride(0),x->storage_stride(1),
        x->storage_stride(2),x->storage_stride(3),int(x->shape[2]),int(x->shape[3]),
        storage(x),scale};
}
TrainingResult finish_operand(Var* x, const float* source, int64_t offset,
                              int64_t elements, float scale) {
    return {source, x->ptr<char>() + offset * x->dsize(), elements, scale, storage(x)};
}

bool needs_staging(Var* x, float scale) {
    return x && (narrow(x) || !x->is_contiguous() || scale != 1.f);
}
bool valid(Var* a, Var* b, Var* v, Var* dy, Var* mask) {
    if (a->shape.size()!=4 || b->shape.size()!=4 || v->shape.size()!=4
        || (a->dtype()!=ns_float32 && !narrow(a))
        || (b->dtype()!=a->dtype() && b->dtype()!=ns_float32)
        || (v->dtype()!=a->dtype() && v->dtype()!=ns_float32)
        || a->shape[0]!=b->shape[0] || a->shape[1]!=b->shape[1] || a->shape[3]!=b->shape[3]
        || b->shape[0]!=v->shape[0] || b->shape[1]!=v->shape[1] || b->shape[2]!=v->shape[2]) return false;
    const auto& s=a->shape;
    if (s[0]<1 || s[1]<1 || s[2]<1
        || s[3]<1 || b->shape[2]<1 || b->shape[2]>4096
        || int64(s[2])*b->shape[2]>workspace_elements/2
        || v->shape[3]<1) return false;
    // The score workspace stays at 32 MiB independent of the batch.
    // Keep a separate total operand budget and retain the tighter
    // admission for the narrow path, which needs FP32 staging.
    const int64 max_elements = narrow(a) ? (1LL << 24) : (1LL << 26);
    if (a->num < 1 || b->num < 1 || v->num < 1 || a->num > max_elements
            || b->num > max_elements || v->num > max_elements) return false;
    const int64 output_size = a->num / s[3] * v->shape[3];
    if (a->num + b->num + v->num + output_size > max_elements) return false;
    const int64 size = a->num / s[3] * b->shape[2];
    if (size < (1 << 17) || size > max_elements) return false;
    if (mask) {
        if (mask->dtype()!=ns_bool || mask->shape.size()!=4 || !mask->is_contiguous()) return false;
        const NanoVector target{s[0],s[1],s[2],b->shape[2]};
        for (int axis=0;axis<4;++axis)
            if (mask->shape[axis]!=1 && mask->shape[axis]!=target[axis]) return false;
    }
    return !dy || ((dy->dtype()==ns_float32 || (narrow(a) && narrow(dy)))
        && dy->shape==NanoVector{s[0],s[1],s[2],v->shape[3]});
}
}

HipblasAttentionRowsOp::HipblasAttentionRowsOp(Var* a, Var* b, Var* v, vector<Var*>&& gs, bool causal, double qscale, double kscale, vector<Var*>&& masks)
    : a(a), b(b), v(v), dy(gs.size()==1?gs[0]:nullptr), mask(masks.size()==1?masks[0]:nullptr), second(nullptr), third(nullptr), causal(causal), qscale(qscale), kscale(kscale) {
    USER_CHECK(gs.size()<=1 && masks.size()<=1 && valid(a,b,v,dy,mask)
        && std::isfinite(qscale) && std::isfinite(kscale)
        && std::abs(qscale)<=std::numeric_limits<float>::max()
        && std::abs(kscale)<=std::numeric_limits<float>::max())
        << "HIP training attention rows require bounded compatible FP32 matrix batches";
    set_flag(OpFlags::_cpu,0);
    set_flag(OpFlags::_cuda,1);
    first=create_output(nullptr,a->dtype());
    if (dy) {
        second=create_output(nullptr,b->dtype());
        third=create_output(nullptr,v->dtype());
    }
}

void HipblasAttentionRowsOp::infer_shape() {
    if (dy) {
        first->set_shape(a->shape);
        second->set_shape(b->shape);
        third->set_shape(v->shape);
    } else first->set_shape(NanoVector{a->shape[0],a->shape[1],a->shape[2],v->shape[3]});
}

void HipblasAttentionRowsOp::run() {
    const bool pack=needs_staging(a,qscale)||needs_staging(b,kscale)
        ||needs_staging(v,1.f)||needs_staging(dy,1.f);
    CHECK(valid(a,b,v,dy,mask));
    const int device=first->device_id;
    auto stream=static_cast<hipStream_t>(backend_ops(BackendId::Rocm).compute_stream(device));
    const int queries=a->shape[2], keys=b->shape[2], dim=a->shape[3], vd=v->shape[3];
    const int heads=int(a->shape[0]*a->shape[1]);
    TrainingBoolMask keep{};
    if (mask) {
        keep.data=mask->ptr<bool>();
        keep.heads=int(a->shape[1]);
        const auto& shape=mask->shape;
        keep.sk=shape[3]==1?0:1;
        keep.sq=shape[2]==1?0:shape[3];
        keep.sh=shape[1]==1?0:int64(shape[2])*shape[3];
        keep.sb=shape[0]==1?0:int64(shape[1])*shape[2]*shape[3];
    }
    const int64 qa=int64(queries)*dim, kb=int64(keys)*dim, vv=int64(keys)*vd;
    const int64 oo=int64(queries)*vd, ss=int64(queries)*keys;
    // On gfx928, the ordinary FP32 product can choose a narrow-output GEMM
    // with poor reuse. Use the transposed product for the aligned, long-K
    // region where accepting a separate transpose pays for the extra traffic.
    const bool gfx928 = is_gfx928_wave64(device);
    const bool transpose = gfx928 && (dy ? dim : vd) == 64 && queries >= 256
        && keys >= 256 && queries % 128 == 0 && keys % 128 == 0;
    const bool wave64_rows = gfx928 && a->dtype() == ns_float32;
    const int64 per_head = dy ? 2*ss : ss + (transpose?oo:0);
    const int capacity=std::min(heads,int(workspace_elements/per_head));
    CHECK(capacity>0);
    // Complete all math for a batch of heads before reusing either tile.
    // Each GEMM is on the same compute stream and no user operand aliases
    // the allocator scratch. Even the backward uses at most 32 MiB total.
    auto* allocator=runtime_executor().temp_allocator;
    Allocation probs(allocator,size_t(capacity)*ss*sizeof(float));
    const int64 auxiliary_size = dy ? ss : (transpose?oo:0);
    Allocation cot(allocator,size_t(capacity)*auxiliary_size*sizeof(float));
    auto* p=static_cast<float*>(probs.ptr);
    auto* ds=static_cast<float*>(cot.ptr);
    // Raw narrow operands need FP32 staging in addition to the bounded score
    // tile. Stage only the active head batch rather than retain graph-wide
    // cast and packing tensors, within the existing whole-operand bound.
    const bool stage_query = pack && needs_staging(a, qscale);
    const bool stage_key = pack && needs_staging(b, kscale);
    const bool stage_value = pack && needs_staging(v, 1.f);
    const bool stage_cotangent = pack && needs_staging(dy, 1.f);
    const bool finish_key = pack && dy && (narrow(b) || float(kscale) != 1.f);
    const bool finish_value = pack && dy && narrow(v);
    const bool narrow_query = narrow(a);
    const bool finish_query = pack && dy && (narrow_query || qscale != 1.f);
    // FP32 products already have the destination dtype. In backward the
    // finish kernel may scale them in place, without an extra output tile.
    // Retain the narrow owner's existing staging and rounding boundaries.
    const bool result_query = pack && narrow_query;
    const bool result_key = finish_key && (narrow_query || narrow(b));
    const int64 input_elements = pack ? int64(capacity) * ((stage_query ? qa : 0)
        + (stage_key ? kb : 0) + (stage_value ? vv : 0) + (stage_cotangent ? oo : 0)) : 0;
    const bool direct_forward = !dy && transpose && result_query;
    const int64 result_elements = pack ? int64(capacity) * (dy ? (result_query ? qa : 0)
        + (result_key ? kb : 0) + (finish_value ? vv : 0) : (result_query && !direct_forward ? oo : 0)) : 0;
    const int64 result_offset=(input_elements+7)/8*8;
    Allocation staging=pack?Allocation(allocator,size_t(result_offset+result_elements)*sizeof(float)):Allocation();
    auto* staged=static_cast<float*>(staging.ptr);
    auto* result=pack?staged+result_offset:nullptr;
    for (int offset=0;offset<heads;offset+=capacity) {
        const int count=std::min(capacity,heads-offset);
        const float *qptr,*kptr,*vptr,*g=nullptr;
        float *oq,*ok=nullptr,*ov=nullptr;
        if(pack) {
            auto* q = staged;
            auto* k = q + (stage_query ? capacity * qa : 0);
            auto* value = k + (stage_key ? capacity * kb : 0);
            auto* grad = value + (stage_value ? capacity * vv : 0);
            auto status = hip_sdpa_training_prepare(stage_query ? operand(a, q, qscale) : TrainingPackOperand{},
                stage_key ? operand(b, k, kscale) : TrainingPackOperand{},
                stage_value ? operand(v, value, 1.f) : TrainingPackOperand{},
                stage_cotangent ? operand(dy, grad, 1.f) : TrainingPackOperand{},
                int(a->shape[1]), offset, count, stream);
            CHECK(status==hipSuccess) << "HIP training attention preparation: " << hipGetErrorString(status);
            qptr = stage_query ? q : a->ptr<float>() + offset * qa;
            kptr = stage_key ? k : b->ptr<float>() + offset * kb;
            vptr = stage_value ? value : v->ptr<float>() + offset * vv;
            oq = result_query ? result : first->ptr<float>() + offset * (dy ? qa : oo);
            if (dy) {
                g = stage_cotangent ? grad : dy->ptr<float>() + offset * oo;
                auto* dk_staging = result + (result_query ? capacity * qa : 0);
                auto* dv_staging = dk_staging + (result_key ? capacity * kb : 0);
                ok = result_key ? dk_staging : second->ptr<float>() + offset * kb;
                ov = finish_value ? dv_staging : third->ptr<float>() + offset * vv;
            }
        } else {
            qptr=a->ptr<float>()+offset*qa;kptr=b->ptr<float>()+offset*kb;vptr=v->ptr<float>()+offset*vv;
            if(dy) {
                g=dy->ptr<float>()+offset*oo;
                oq=first->ptr<float>()+offset*qa;ok=second->ptr<float>()+offset*kb;ov=third->ptr<float>()+offset*vv;
            } else oq=first->ptr<float>()+offset*oo;
        }
        // Row-major P = normalize(A @ B^T). A and B were scaled in FP32 by
        // the same split-scale policy as the canonical GEMM path.
        hipblas_sgemm_policy(device,HIPBLAS_OP_T,HIPBLAS_OP_N,keys,queries,dim,
            kptr,dim,qptr,dim,p,keys,false,kb,qa,ss,count);
        keep.head_offset=offset;
        auto status=hip_sdpa_training_rows(p,nullptr,count*queries,keys,queries,causal,stream,keep,wave64_rows);
        CHECK(status==hipSuccess) << "HIP training attention normalize: " << hipGetErrorString(status);
        if (!dy) {
            // The channel-major GEMM already holds a full FP32 accumulator.
            // Transpose directly to narrow storage to avoid an intermediate
            // FP32 output traversal followed by a separate cast launch.
            void* direct = direct_forward
                ? first->ptr<char>() + offset * oo * first->dsize() : nullptr;
            probability_product(device,p,vptr,transpose?ds:nullptr,oq,
                                count,queries,keys,vd,stream,direct,storage(first));
            if(result_query && !direct) {
                status = hip_sdpa_training_finish(finish_operand(first, oq, offset * oo,
                    count * oo, 1.f), {}, {}, stream);
                CHECK(status==hipSuccess) << "HIP training attention output: " << hipGetErrorString(status);
            }
            continue;
        }
        // dV = P^T @ dO, dS = project(P, dO @ V^T).
        hipblas_sgemm_policy(device,HIPBLAS_OP_N,HIPBLAS_OP_T,vd,keys,queries,
            g,vd,p,keys,ov,vd,false,oo,ss,vv,count);
        hipblas_sgemm_policy(device,HIPBLAS_OP_T,HIPBLAS_OP_N,keys,queries,vd,
            vptr,vd,g,vd,ds,keys,false,vv,oo,ss,count);
        status=hip_sdpa_training_rows(ds,p,count*queries,keys,queries,false,stream,{},wave64_rows);
        CHECK(status==hipSuccess) << "HIP training attention projection: " << hipGetErrorString(status);
        // dA = dS @ B, dB = dS^T @ A; final scales/casts remain outside.
        // The probabilities are dead after projection. Reuse their tile
        // for the channel-major dQ when it fits (channels <= keys).
        probability_product(device,ds,kptr,transpose?p:nullptr,oq,
                            count,queries,keys,dim,stream);
        hipblas_sgemm_policy(device,HIPBLAS_OP_N,HIPBLAS_OP_T,dim,keys,queries,
            qptr,dim,ds,keys,ok,dim,false,qa,ss,kb,count);
        if(pack) {
            // FP32 shared-head gradients may be written directly. Scaled
            // dK still applies the scale after GEMM before it leaves the op.
            status = hip_sdpa_training_finish(
                finish_query ? finish_operand(first, oq, offset * qa, count * qa, qscale) : TrainingResult{},
                finish_key ? finish_operand(second, ok, offset * kb, count * kb, kscale) : TrainingResult{},
                finish_value ? finish_operand(third, ov, offset * vv, count * vv, 1.f) : TrainingResult{},
                stream);
            CHECK(status==hipSuccess) << "HIP training attention gradients: " << hipGetErrorString(status);
        }
    }
}
} // namespace jittor
