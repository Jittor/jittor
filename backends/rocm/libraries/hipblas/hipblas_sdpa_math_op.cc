#include "hipblas_sdpa_math_op.h"
#include "hipblas_wrapper.h"
#include "sdpa_math.h"
#include "core/executor.h"
#include "core/var.h"
#include "mem/allocator.h"
#include "ops/op_register.h"
#include "runtime/backend.h"
#include "runtime/float32_precision.h"
#include <algorithm>
#include <cmath>
#include <climits>
#include <cstring>
#include <limits>
#include <map>
#include <tuple>

namespace jittor {
namespace {

constexpr size_t workspace_limit = 256ULL << 20;

bool float_storage(NanoString dtype) {
    return dtype == ns_float32 || dtype == ns_float16 || dtype == ns_bfloat16;
}
SdpaStorage storage_type(NanoString dtype) {
    return dtype == ns_float32 ? SdpaStorage::Float32 :
        dtype == ns_float16 ? SdpaStorage::Float16 : SdpaStorage::BFloat16;
}

void check_hip(hipError_t status, const char* operation) {
    CHECK(status == hipSuccess) << operation << ": " << hipGetErrorString(status);
}

struct Geometry {
    int batch, heads, queries, keys, dim, value_dim, batch_heads, tile;
    int64 qnum, knum, vnum, onum, snum, mnum;
    size_t qbytes, kbytes, vbytes, obytes, sbytes, mbytes;
    bool direct_layout;
};

bool token_major_view(Var* x) {
    const auto& shape = x->shape;
    return shape[0] == 1 && x->storage_stride(3) == 1
        && x->storage_stride(1) == shape[3]
        && x->storage_stride(2) == int64(shape[1]) * shape[3];
}

bool supported_matrix_layout(Var* x) {
    return x->is_contiguous() || token_major_view(x);
}

bool direct_matrix_layout(Var* q, Var* k, Var* v, bool causal) {
    return !causal && q->dtype()==ns_float32 && k->dtype()==ns_float32
        && v->dtype()==ns_float32 && q->shape.size()==4 && k->shape.size()==4
        && v->shape.size()==4 && q->shape[0]==1 && k->shape[0]==1 && v->shape[0]==1
        && supported_matrix_layout(q) && supported_matrix_layout(k) && supported_matrix_layout(v);
}

struct MatrixLayout { int leading; int64 batch_stride; };

MatrixLayout matrix_layout(Var* x, bool staged) {
    if (staged || x->is_contiguous())
        return {int(x->shape[3]), int64(x->shape[2])*x->shape[3]};
    return {int(x->storage_stride(2)), x->storage_stride(1)};
}

TrainingPackOperand pack_operand(Var* input, float* output, float scale) {
    return {input->ptr<void>(), output, input->storage_stride(0), input->storage_stride(1),
        input->storage_stride(2), input->storage_stride(3), int(input->shape[2]),
        int(input->shape[3]), storage_type(input->dtype()), scale};
}

// Check each intermediate product before narrowing dimensions or multiplying
// bytes. Keeping the bound conservative is intentional: larger shapes stay
// on the existing chunked math/composite route.
int64 product(const NanoVector& shape) {
    int64 count = 1;
    for (int axis=0; axis<shape.size(); ++axis) {
        const auto size=shape[axis];
        USER_CHECK(size > 0 && size <= INT_MAX && count <= INT_MAX/size)
            << "invalid or oversized HIP math attention geometry";
        count *= size;
    }
    return count;
}

Geometry geometry(Var* q, Var* k, Var* v, Var* mask, float64 qscale, float64 kscale,
        bool is_causal) {
    USER_CHECK(q->shape.size()==4 && k->shape.size()==4 && v->shape.size()==4
        && float_storage(q->dtype()) && q->dtype()==k->dtype() && q->dtype()==v->dtype())
        << "HIP math attention requires equal FP32/FP16/BF16 [B,H,L,D] inputs";
    USER_CHECK(q->shape[0]==k->shape[0] && q->shape[0]==v->shape[0]
        && q->shape[1]==k->shape[1] && q->shape[1]==v->shape[1]
        && q->shape[3]==k->shape[3] && k->shape[2]==v->shape[2])
        << "HIP math attention batch/head/inner dimensions mismatch";
    USER_CHECK(std::isfinite(qscale) && std::isfinite(kscale)
        && std::abs(qscale)<=std::numeric_limits<float>::max()
        && std::abs(kscale)<=std::numeric_limits<float>::max())
        << "HIP math attention scale must fit finite FP32";
    Geometry g{};
    g.qnum=product(q->shape);
    g.knum=product(k->shape);
    g.vnum=product(v->shape);
    g.batch=int(q->shape[0]);g.heads=int(q->shape[1]);g.queries=int(q->shape[2]);
    g.keys=int(k->shape[2]);g.dim=int(q->shape[3]);g.value_dim=int(v->shape[3]);
    g.batch_heads=g.batch*g.heads;
    USER_CHECK(g.keys<=8192) << "HIP math attention softmax width exceeds 8192";
    g.onum=product(NanoVector{g.batch,g.heads,g.queries,g.value_dim});
    USER_CHECK(!is_causal || (g.queries == g.keys && !mask))
        << "HIP causal math attention requires square Q/K and no explicit mask";
    if (mask) {
        const auto mask_dtype=mask->dtype();
        USER_CHECK(mask->shape.size()==4 && (mask_dtype==ns_bool
            || mask_dtype==ns_float32 || mask_dtype==q->dtype()))
            << "HIP math attention accepts rank-four boolean or additive floating masks";
        const NanoVector target{g.batch,g.heads,g.queries,g.keys};
        for (int axis=0; axis<4; ++axis)
            USER_CHECK(mask->shape[axis]==1 || mask->shape[axis]==target[axis])
                << "HIP math attention invalid broadcast mask";
        g.mnum=product(mask->shape);
    }
    const bool low=q->dtype()!=ns_float32;
    const bool dense=q->is_contiguous() && k->is_contiguous() && v->is_contiguous();
    g.direct_layout=!dense && direct_matrix_layout(q,k,v,is_causal);
    USER_CHECK(dense || g.direct_layout) << "HIP math attention unsupported operand layout";
    USER_CHECK(!mask || mask->is_contiguous()) << "HIP math attention requires a dense mask";
    g.qbytes=(low || qscale!=1.)?size_t(g.qnum)*sizeof(float):0;
    g.kbytes=(low || kscale!=1.)?size_t(g.knum)*sizeof(float):0;
    g.vbytes=low?size_t(g.vnum)*sizeof(float):0;
    g.obytes=low?size_t(g.onum)*sizeof(float):0;
    g.mbytes=mask && (mask->dtype()==ns_float16 || mask->dtype()==ns_bfloat16)
        ?size_t(g.mnum)*sizeof(float):0;
    const size_t fixed=g.qbytes+g.kbytes+g.vbytes+g.obytes+g.mbytes;
    USER_CHECK(fixed <= workspace_limit) << "HIP math attention temporary buffers exceed 256 MiB";
    g.tile=is_causal?std::min(g.queries,256):g.queries;
    if (is_causal) {
        // Use the full-width score tile for exact legacy sentinel/PV semantics.
        // Bound every byte count before the multiplication, even for very
        // large batch/head counts which will be declined.
        const size_t row_bytes=size_t(g.batch_heads)*g.keys*sizeof(float);
        if (size_t(g.tile) > (workspace_limit-fixed)/row_bytes)
            g.tile=std::min(g.queries,128);
        USER_CHECK(size_t(g.tile) <= (workspace_limit-fixed)/row_bytes)
            << "HIP causal math attention score tile exceeds 256 MiB";
    }
    g.snum=product(NanoVector{g.batch,g.heads,g.tile,g.keys});
    g.sbytes=size_t(g.snum)*sizeof(float);
    USER_CHECK(g.sbytes <= workspace_limit-fixed)
        << "HIP math attention temporary buffers exceed 256 MiB";
    return g;
}

bool hcu_narrow_pv(int device, const Geometry& g) {
    // The ordinary FP32 NN product can underutilize the narrow output tile on
    // gfx928. Restrict calibration to substantially batched, aligned products
    // where a separate output-sized transpose could amortize its own traffic.
    if (g.batch_heads < 8 || g.batch_heads > 65535 || g.queries < 256 || g.keys < 256
            || g.value_dim > 128 || g.value_dim % 16 != 0) return false;
    const size_t bytes = size_t(g.onum)*sizeof(float);
    const size_t existing = g.qbytes+g.kbytes+g.vbytes+g.sbytes+g.obytes+g.mbytes;
    // Narrow storage already has an FP32 output workspace; its alternate
    // layout will transpose and cast directly from that same allocation.
    if (bytes > (16ULL << 20) || (!g.obytes && bytes > workspace_limit-existing)) return false;
    static thread_local std::map<int, bool> devices;
    auto found = devices.find(device);
    if (found != devices.end()) return found->second;
    hipDeviceProp_t properties{};
    check_hip(hipGetDeviceProperties(&properties,device),"HIP math attention device properties");
    return devices.emplace(device,std::strncmp(properties.gcnArchName,"gfx928",6)==0).first->second;
}

void probability_product(int device,const Geometry& g,const float* scores,const float* values,
        const MatrixLayout& value_layout,float* output,void* storage_output,
        SdpaStorage dtype,hipStream_t stream) {
    const bool narrow = dtype != SdpaStorage::Float32;
    auto ordinary = [&] {
        hipblas_sgemm_policy(device,HIPBLAS_OP_N,HIPBLAS_OP_N,
            g.value_dim,g.queries,g.keys,values,value_layout.leading,scores,g.keys,output,g.value_dim,true,
            value_layout.batch_stride,int64(g.queries)*g.keys,
            int64(g.queries)*g.value_dim,g.batch_heads);
        if (narrow)
            check_hip(hip_sdpa_cast_output(output,storage_output,g.onum,dtype,stream),
                "HIP math attention final cast");
    };
    // This is a strict-FP32 schedule choice, not a change to the float32
    // math policy, the probabilities, the value mask, or the result layout.
    if (float32_matmul_tier()!=F32_HIGHEST || !hcu_narrow_pv(device,g)) {
        ordinary();
        return;
    }
    // Include the live value layout and final storage conversion in the plan.
    // FP32 token-major values and dense widened narrow values may have the
    // same logical geometry but different leading/batch strides or cast costs.
    using PlanKey = std::tuple<int,int,int,int,int,int,int64,int>;
    static thread_local std::map<PlanKey,bool> plans;
    PlanKey key(device,g.batch_heads,g.queries,g.keys,g.value_dim,
                value_layout.leading,value_layout.batch_stride,int(dtype));
    auto found=plans.find(key);
    if (found!=plans.end() && !found->second) {
        ordinary();
        return;
    }
    if (found==plans.end()) {
        hipStreamCaptureStatus capture;
        check_hip(hipStreamIsCapturing(stream,&capture),"HIP math attention capture status");
        if (capture!=hipStreamCaptureStatusNone || plans.size()>=128) {
            ordinary();
            return;
        }
    }
    Allocation temporary(runtime_executor().temp_allocator,narrow?0:size_t(g.onum)*sizeof(float));
    auto scratch=narrow?output:static_cast<float*>(temporary.ptr);
    auto transposed = [&] {
        hipblas_sgemm_policy(device,HIPBLAS_OP_T,HIPBLAS_OP_T,
            g.queries,g.value_dim,g.keys,scores,g.keys,values,value_layout.leading,scratch,g.queries,true,
            int64(g.queries)*g.keys,value_layout.batch_stride,
            int64(g.queries)*g.value_dim,g.batch_heads);
        if (narrow)
            check_hip(hip_sdpa_transpose_cast_output(scratch,storage_output,g.batch_heads,
                g.queries,g.value_dim,dtype,stream),"HIP math attention transpose and cast");
        else
            check_hip(hip_sdpa_transpose_training_output(scratch,output,g.batch_heads,
                g.queries,g.value_dim,stream),"HIP math attention transpose");
    };
    if (found==plans.end()) {
        // Warm each actual product, then measure the complete device route
        // (including the alternate transpose) twice in opposite order. The
        // output is private until this op returns. No tuning in device graph
        // recording; retain the original route unless the win is substantial.
        struct TimingEvents {
            hipEvent_t start=nullptr,end=nullptr;
            ~TimingEvents(){if(start)hipEventDestroy(start);if(end)hipEventDestroy(end);}
        } events;
        check_hip(hipEventCreate(&events.start),"HIP math attention timer");
        check_hip(hipEventCreate(&events.end),"HIP math attention timer");
        ordinary(); transposed();
        auto measure = [&](auto&& launch) {
            check_hip(hipEventRecord(events.start,stream),"HIP math attention timer start");
            for(int i=0;i<3;++i)launch();
            check_hip(hipEventRecord(events.end,stream),"HIP math attention timer end");
            check_hip(hipEventSynchronize(events.end),"HIP math attention timing wait");
            float elapsed=0;
            check_hip(hipEventElapsedTime(&elapsed,events.start,events.end),"HIP math attention elapsed time");
            return elapsed;
        };
        float normal1=measure(ordinary), alternate1=measure(transposed);
        float alternate2=measure(transposed), normal2=measure(ordinary);
        bool use_transposed=std::max(alternate1,alternate2)<0.8f*std::min(normal1,normal2);
        found=plans.emplace(key,use_transposed).first;
    }
    if(found->second) transposed();
    else ordinary();
}

} // namespace

HipblasSdpaMathOp::HipblasSdpaMathOp(Var* q,Var* k,Var* v, vector<Var*>&& masks,
        float64 qscale,float64 kscale,bool is_causal)
    : q(q), k(k), v(v), mask(masks.empty()?nullptr:masks[0]), qscale(qscale), kscale(kscale),
      is_causal(is_causal) {
    USER_CHECK(masks.size()<=1);
    // The native maker now admits storage views, but direct callers with
    // other layouts must retain the old implicit contiguous adaptation.
    // Rebuild only those calls; public SDPA already normalizes them.
    if (((!q->is_contiguous() || !k->is_contiguous() || !v->is_contiguous())
            && !direct_matrix_layout(q,k,v,is_causal)) || (mask && !mask->is_contiguous())) {
        auto dq=contiguous_storage(q), dk=contiguous_storage(k), dv=contiguous_storage(v);
        VarPtr dm=mask?contiguous_storage(mask):VarPtr();
        vector<Var*> normalized_masks;
        if (dm.ptr) normalized_masks.push_back(dm.ptr);
        static const auto make=op_constructor<VarPtr,Var*,Var*,Var*,vector<Var*>&&,
            float64,float64,bool>("hipblas_sdpa_math");
        forward(make(dq.ptr,dk.ptr,dv.ptr,move(normalized_masks),qscale,kscale,is_causal));
        return;
    }
    geometry(q,k,v,mask,qscale,kscale,is_causal);
    set_flag(OpFlags::_cpu,0);
    set_flag(OpFlags::_cuda,1);
    result=create_output(nullptr,q->dtype());
}

void HipblasSdpaMathOp::infer_shape() {
    result->set_shape(NanoVector{q->shape[0],q->shape[1],q->shape[2],v->shape[3]});
}

void HipblasSdpaMathOp::run() {
    const auto g=geometry(q,k,v,mask,qscale,kscale,is_causal);
    const int device=result->device_id;
    auto stream=static_cast<hipStream_t>(backend_ops(BackendId::Rocm).compute_stream(device));
    auto* allocator=runtime_executor().temp_allocator;
    Allocation qwide(allocator,g.qbytes), kwide(allocator,g.kbytes), vwide(allocator,g.vbytes);
    Allocation scores(allocator,g.sbytes), owide(allocator,g.obytes), mwide(allocator,g.mbytes);
    auto qp=g.qbytes?static_cast<float*>(qwide.ptr):q->ptr<float>();
    auto kp=g.kbytes?static_cast<float*>(kwide.ptr):k->ptr<float>();
    auto vp=g.vbytes?static_cast<float*>(vwide.ptr):v->ptr<float>();
    auto op=g.obytes?static_cast<float*>(owide.ptr):result->ptr<float>();
    auto sp=static_cast<float*>(scores.ptr);
    const auto dtype=storage_type(q->dtype());
    // Widen/scale the actual operands before the FP32 products, in one HIP
    // launch when at least one temporary operand is needed.
    if (g.qbytes || g.kbytes || g.vbytes) {
        if (g.direct_layout) {
            // Reuse the stride-aware FP32 packing kernel. This folds the
            // layout conversion of each scaled operand into its existing
            // pre-GEMM multiplication without changing the scale order.
            check_hip(hip_sdpa_training_prepare(g.qbytes?pack_operand(q,qp,float(qscale)):TrainingPackOperand{},
                g.kbytes?pack_operand(k,kp,float(kscale)):TrainingPackOperand{},
                g.vbytes?pack_operand(v,vp,1.f):TrainingPackOperand{}, TrainingPackOperand{},
                g.heads, 0, g.batch_heads, stream), "HIP math attention prepare strided QKV");
        } else {
            check_hip(hip_sdpa_prepare(q->mem_ptr,k->mem_ptr,v->mem_ptr,qp,kp,vp,
                g.qbytes?g.qnum:0,g.kbytes?g.knum:0,g.vbytes?g.vnum:0,
                float(qscale),float(kscale),dtype,stream),"HIP math attention prepare QKV");
        }
    }
    const auto qlayout=matrix_layout(q,g.qbytes), klayout=matrix_layout(k,g.kbytes),
        vlayout=matrix_layout(v,g.vbytes);
    const void* mp=nullptr;
    const bool keep_mask=mask && mask->dtype()==ns_bool;
    int64 sb=0,sh=0,sq=0,sk=0;
    if (mask) {
        if (g.mbytes) {
            auto* widened=static_cast<float*>(mwide.ptr);
            check_hip(hip_sdpa_prepare(mask->mem_ptr,nullptr,nullptr,widened,nullptr,nullptr,
                g.mnum,0,0,1.f,1.f,storage_type(mask->dtype()),stream),"HIP math attention widen mask");
            mp=widened;
        } else mp=mask->mem_ptr;
        const auto& shape=mask->shape;
        sk=shape[3]==1?0:1;
        sq=shape[2]==1?0:shape[3];
        sh=shape[1]==1?0:shape[2]*shape[3];
        sb=shape[0]==1?0:shape[1]*shape[2]*shape[3];
    }
    // QK needs only the visible prefix for a causal tile. Scores still have
    // the FULL key width: the old composite uses finite -1e30 for masked
    // scores and performs PV over all V (including possible nonfinite masked
    // values). This preserves those observable exceptional-value semantics,
    // unlike truncating the PV GEMM or replacing the sentinel with -inf.
    // The Q/K/V buffers were widened/scaled once outside this loop. Each
    // query/output pointer is offset within a head, but the batch strides
    // continue to include the full sequence length.
    for (int start=0; start<g.queries; start+=g.tile) {
        const int chunk=std::min(g.tile,g.queries-start);
        const int prefix=is_causal?std::min(g.keys,start+chunk):g.keys;
        const int64 score_stride=int64(chunk)*g.keys;
        // Row-major scores = Q @ K^T, using column-major C^T = K @ Q^T.
        // Only the first prefix elements per row are populated. ldc is the
        // FULL key width so the softmax can synthesize the skipped suffix.
        hipblas_sgemm_policy(device,HIPBLAS_OP_T,HIPBLAS_OP_N,
            prefix,chunk,g.dim,kp,klayout.leading,qp+int64(start)*qlayout.leading,
            qlayout.leading,sp,g.keys,true,klayout.batch_stride,qlayout.batch_stride,
            score_stride,g.batch_heads);
        // The causal reader checks the global column first, before touching
        // score memory. Future QK values need never be loaded or written.
        if (is_causal)
            check_hip(hip_sdpa_causal_softmax(sp,int64(g.batch_heads)*chunk,g.keys,
                chunk,start,stream),"HIP causal math attention softmax");
        else
            check_hip(hip_sdpa_softmax(sp,int64(g.batch_heads)*chunk,g.keys,chunk,g.heads,
                mp,keep_mask,sb,sh,sq,sk,stream),"HIP math attention softmax");
        // Row-major result = P @ V (column-major result^T = V^T @ P^T).
        // Full-length PV deliberately preserves 0*NaN/Inf in masked V.
        if (!is_causal) {
            probability_product(device,g,sp,vp,vlayout,op,result->mem_ptr,dtype,stream);
        } else {
            hipblas_sgemm_policy(device,HIPBLAS_OP_N,HIPBLAS_OP_N,
                g.value_dim,chunk,g.keys,vp,vlayout.leading,sp,g.keys,
                op+int64(start)*g.value_dim,g.value_dim,true,
                vlayout.batch_stride,score_stride,
                int64(g.queries)*g.value_dim,g.batch_heads);
        }
    }
    if (is_causal && g.obytes)
        check_hip(hip_sdpa_cast_output(op,result->mem_ptr,g.onum,dtype,stream),
            "HIP math attention final cast");
}

} // namespace jittor
