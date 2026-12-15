#include "sdpa_math.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <algorithm>
#include <cstdint>

namespace jittor {
namespace {

constexpr int threads = 256;

// Widen the original storage values before multiplying by a float32 scale.
// The GEMM inputs are rounded FP32 just like the existing composite, rather
// than moving the scale to GEMM alpha or casting probabilities down earlier.
template<class T>
__global__ void prepare(const T* q, const T* k, const T* v,
        float* qo, float* ko, float* vo, int64_t qn, int64_t kn, int64_t vn,
        float qs, float ks) {
    for (int64_t idx = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
         idx < qn + kn + vn; idx += int64_t(gridDim.x)*blockDim.x) {
        if (idx < qn) {
            const float value = float(q[idx]);
            qo[idx] = qs == 1.f ? value : value * qs;
        } else if (idx < qn + kn) {
            const int64_t i = idx-qn;
            const float value = float(k[i]);
            ko[i] = ks == 1.f ? value : value * ks;
        } else {
            const int64_t i = idx-qn-kn;
            vo[i] = float(v[i]);
        }
    }
    return;
}

template<class T>
__global__ void cast_output(const float* input, T* output, int64_t count) {
    for (int64_t i = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
         i < count; i += int64_t(gridDim.x)*blockDim.x)
        output[i] = T(input[i]);
    return;
}

// Use full hardware waves for medium rows, logical subgroups for short rows.
__device__ float group_max(float value, int group=32) {
    for (int offset=group/2; offset; offset>>=1)
        value=fmaxf(value,__shfl_down(value,offset,group));
    return value;
}
__device__ float group_sum(float value, int group=32) {
    for (int offset=group/2; offset; offset>>=1)
        value+=__shfl_down(value,offset,group);
    return value;
}

struct MaskLayout {
    const void* values;
    int queries, heads, query_start;
    int64_t sb, sh, sq, sk;
    __device__ int64_t offset(int64_t row) const {
        const int64_t bh = row / queries;
        return (bh / heads)*sb + (bh % heads)*sh + (row % queries)*sq;
    }
};

// Using a zero shift for a masked row whose maximum is -inf makes all -inf
// entries exponentiate to zero while NaN and +inf scores still propagate NaN
// through the sum, matching Jittor's zero_all_neg_inf softmax contract.
__device__ __forceinline__ float softmax_shift(float maximum, bool zero_neg_inf) {
    return zero_neg_inf && maximum == -INFINITY ? 0.f : maximum;
}
__device__ __forceinline__ float softmax_inverse(float sum, bool zero_neg_inf) {
    return zero_neg_inf && sum == 0.f ? 0.f : __frcp_rn(sum);
}

template<bool Masked, bool Causal, bool KeepMask>
__device__ float load_score(const float* scores, int64_t base, int col,
        int width, MaskLayout mask, int64_t mask_base, int last_visible) {
    if (col >= width) return -INFINITY;
    // Match the canonical attention composite: both causal and boolean masks
    // use -inf. Read the sentinel directly before touching the prefix GEMM score.
    if (Causal && col > last_visible) return -INFINITY;
    if (KeepMask) {
        const auto* keep=static_cast<const bool*>(mask.values);
        if (!keep[mask_base+int64_t(col)*mask.sk]) return -INFINITY;
        return scores[base+col];
    }
    float score = scores[base+col];
    if (Masked) {
        const auto* biases=static_cast<const float*>(mask.values);
        score += biases[mask_base+int64_t(col)*mask.sk];
    }
    return score;
}

template<int Items, bool Masked, bool Causal, bool KeepMask>
__global__ __launch_bounds__(256) void softmax_small(float* scores, int width, int64_t rows,
        MaskLayout mask) {
    const int group=Items>=4?warpSize:32;
    const int per_thread=(Items*32+group-1)/group;
    const int lane=threadIdx.x%group;
    const int64_t row=int64_t(blockIdx.x)*(256/group)+threadIdx.x/group;
    if(row>=rows)return;
    const int64_t base=row*width;
    const int64_t mb=Masked?mask.offset(row):0;
    const int last_visible=Causal?mask.query_start+int(row)%mask.queries:width-1;
    float values[Items];
    float maxval=-INFINITY;
    #pragma unroll
    for (int i=0;i<per_thread;i++) {
        const int col=lane+i*group;
        float value=load_score<Masked,Causal,KeepMask>(scores,base,col,width,mask,mb,last_visible);
        values[i]=value;maxval=fmaxf(maxval,value);
    }
    const float maximum=softmax_shift(__shfl(group_max(maxval,group),0,group), Masked);
    float total=0.f;
    #pragma unroll
    for (int i=0;i<per_thread;i++) {values[i]=expf(values[i]-maximum);total+=values[i];}
    const float inverse=softmax_inverse(__shfl(group_sum(total,group),0,group), Masked);
    // All reads for this subgroup's row are complete before it writes its
    // disjoint locations back in place.
    #pragma unroll
    for (int i=0;i<per_thread;i++) {
        const int col=lane+i*group;
        if(col<width)scores[base+col]=values[i]*inverse;
    }
    return;
}

template<int Items, bool Masked, bool Causal, bool KeepMask>
__global__ __launch_bounds__(256) void softmax_large(float* scores, int width, MaskLayout mask) {
    const int64_t row=blockIdx.x;
    const int64_t base=row*width;
    const int64_t mb=Masked?mask.offset(row):0;
    const int last_visible=Causal?mask.query_start+int(row)%mask.queries:width-1;
    const int tid=threadIdx.x,lane=tid%32,group=tid/32;
    __shared__ float maxima[8],sums[8];
    float values[Items];
    float maxval=-INFINITY;
    #pragma unroll
    for(int i=0;i<Items;i++) {
        const int col=tid+i*256;
        const float value=load_score<Masked,Causal,KeepMask>(scores,base,col,width,mask,mb,last_visible);
        values[i]=value;maxval=fmaxf(maxval,value);
    }
    maxval=group_max(maxval);
    if(lane==0)maxima[group]=maxval;
    __syncthreads();
    if(group==0) {
        float m=group_max(lane<8?maxima[lane]:-INFINITY);
        if(lane==0)maxima[0]=m;
    }
    __syncthreads();
    const float maximum=softmax_shift(maxima[0], Masked);
    float total=0.f;
    #pragma unroll
    for(int i=0;i<Items;i++){values[i]=expf(values[i]-maximum);total+=values[i];}
    total=group_sum(total);
    if(lane==0)sums[group]=total;
    __syncthreads();
    if(group==0) {
        float s=group_sum(lane<8?sums[lane]:0.f);
        if(lane==0)sums[0]=s;
    }
    __syncthreads();
    const float inverse=softmax_inverse(sums[0], Masked);
    #pragma unroll
    for(int i=0;i<Items;i++) {
        const int col=tid+i*256;
        if(col<width)scores[base+col]=values[i]*inverse;
    }
    return;
}

} // namespace

hipError_t hip_sdpa_prepare(const void* q,const void* k,const void* v,
    float* qout,float* kout,float* vout,int64_t qnum,int64_t knum,int64_t vnum,
    float qscale,float kscale,SdpaStorage dtype,hipStream_t stream) {
    int blocks=int(std::min<int64_t>((qnum+knum+vnum+threads-1)/threads,65536));
    if(!blocks)return hipSuccess;
    if(dtype==SdpaStorage::Float32)
        prepare<<<blocks,threads,0,stream>>>(static_cast<const float*>(q),
            static_cast<const float*>(k),static_cast<const float*>(v),qout,kout,vout,
            qnum,knum,vnum,qscale,kscale);
    else if(dtype==SdpaStorage::Float16)
        prepare<<<blocks,threads,0,stream>>>(static_cast<const __half*>(q),
            static_cast<const __half*>(k),static_cast<const __half*>(v),qout,kout,vout,
            qnum,knum,vnum,qscale,kscale);
    else
        prepare<<<blocks,threads,0,stream>>>(static_cast<const hip_bfloat16*>(q),
            static_cast<const hip_bfloat16*>(k),static_cast<const hip_bfloat16*>(v),qout,kout,vout,
            qnum,knum,vnum,qscale,kscale);
    return hipGetLastError();
}

hipError_t hip_sdpa_cast_output(const float* input,void* output,int64_t count,
        SdpaStorage dtype,hipStream_t stream) {
    int blocks=int(std::min<int64_t>((count+threads-1)/threads,65536));
    if(!blocks)return hipSuccess;
    if(dtype==SdpaStorage::Float16)
        cast_output<<<blocks,threads,0,stream>>>(input,static_cast<__half*>(output),count);
    else if(dtype==SdpaStorage::BFloat16)
        cast_output<<<blocks,threads,0,stream>>>(input,static_cast<hip_bfloat16*>(output),count);
    else return hipErrorInvalidValue;
    return hipGetLastError();
}

// Keep the existing exact register count for short rows and common long
// transformer shapes; pad other long widths only with -inf/zero lanes.
template<bool Masked, bool Causal, bool KeepMask=false>
static hipError_t launch_softmax(float* scores,int64_t rows,int width,
        MaskLayout layout,hipStream_t stream) {
    if(width<=256) {
        // Conservative on wave32: excess groups exit before accessing scores.
        const int rows_per_block=width>96?4:8;
        int blocks=int((rows+rows_per_block-1)/rows_per_block);
        switch((width+31)/32) {
#define SDPA_SMALL(N) case N: softmax_small<N,Masked,Causal,KeepMask><<<blocks,threads,0,stream>>>(scores,width,rows,layout);break
            SDPA_SMALL(1); SDPA_SMALL(2); SDPA_SMALL(3); SDPA_SMALL(4);
            SDPA_SMALL(5); SDPA_SMALL(6); SDPA_SMALL(7); SDPA_SMALL(8);
#undef SDPA_SMALL
        }
    } else {
        int blocks=int(rows);
#define SDPA_LARGE(N) softmax_large<N,Masked,Causal,KeepMask><<<blocks,threads,0,stream>>>(scores,width,layout)
        if(width<=512) SDPA_LARGE(2);
        else if(width<=768) SDPA_LARGE(3);
        else if(width<=1024) SDPA_LARGE(4);
        else if(width<=1280) SDPA_LARGE(5);
        else if(width<=1536) SDPA_LARGE(6);
        else if(width<=1792) SDPA_LARGE(7);
        else if(width<=2048) SDPA_LARGE(8);
        else if(width<=4096) SDPA_LARGE(16);
        else SDPA_LARGE(32);
#undef SDPA_LARGE
    }
    return hipGetLastError();
}

hipError_t hip_sdpa_softmax(float* scores,int64_t rows,int width,
        int queries,int heads,const void* mask,bool keep_mask,int64_t sb,int64_t sh,
        int64_t sq,int64_t sk,hipStream_t stream) {
    if(!rows)return hipSuccess;
    if(width<=0 || width>8192 || queries<=0 || heads<=0)return hipErrorInvalidValue;
    MaskLayout layout{mask,queries,heads,0,sb,sh,sq,sk};
    if (keep_mask) {
        if (!mask) return hipErrorInvalidValue;
        return launch_softmax<true,false,true>(scores,rows,width,layout,stream);
    }
    return mask ? launch_softmax<true,false>(scores,rows,width,layout,stream)
                : launch_softmax<false,false>(scores,rows,width,layout,stream);
}

hipError_t hip_sdpa_causal_softmax(float* scores,int64_t rows,int width,
        int queries,int query_start,hipStream_t stream) {
    if(!rows)return hipSuccess;
    if(width<=0 || width>8192 || queries<=0 || query_start<0
            || query_start>width-queries || rows%queries!=0)return hipErrorInvalidValue;
    MaskLayout layout{nullptr,queries,1,query_start,0,0,0,0};
    return launch_softmax<false,true>(scores,rows,width,layout,stream);
}

namespace {
// One block transposes a 32x32 tile of the physical GEMM result.
template<class T>
__global__ void transpose_training_output(const float* source, T* output,
                                          int queries, int channels) {
    constexpr int tile_size = 32;
    constexpr int rows_per_block = 8;
    __shared__ float tile[tile_size][tile_size + 1];
    const int query_tile = blockIdx.x * tile_size;
    const int channel_tile = blockIdx.y * tile_size;
    const int64_t head = int64_t(blockIdx.z) * queries * channels;
    for (int i = threadIdx.y; i < tile_size; i += rows_per_block) {
        const int channel = channel_tile + i;
        const int query = query_tile + threadIdx.x;
        if (channel < channels && query < queries)
            tile[i][threadIdx.x] = source[head + int64_t(channel) * queries + query];
    }
    __syncthreads();
    for (int i = threadIdx.y; i < tile_size; i += rows_per_block) {
        const int query = query_tile + i;
        const int channel = channel_tile + threadIdx.x;
        if (query < queries && channel < channels)
            output[head + int64_t(query) * channels + channel] = T(tile[threadIdx.x][i]);
    }
    return;
}
} // namespace

hipError_t hip_sdpa_transpose_training_output(const float* source, float* output,
        int heads, int queries, int channels, hipStream_t stream) {
    const dim3 grid((queries + 31) / 32, (channels + 31) / 32, heads);
    transpose_training_output<float><<<grid,dim3(32,8),0,stream>>>(source,output,queries,channels);
    return hipGetLastError();
}

hipError_t hip_sdpa_transpose_cast_output(const float* source, void* output,
        int heads, int queries, int channels, SdpaStorage dtype, hipStream_t stream) {
    const dim3 grid((queries + 31) / 32, (channels + 31) / 32, heads);
    if (dtype == SdpaStorage::Float16)
        transpose_training_output<__half><<<grid,dim3(32,8),0,stream>>>(
            source,static_cast<__half*>(output),queries,channels);
    else if (dtype == SdpaStorage::BFloat16)
        transpose_training_output<hip_bfloat16><<<grid,dim3(32,8),0,stream>>>(
            source,static_cast<hip_bfloat16*>(output),queries,channels);
    else return hipErrorInvalidValue;
    return hipGetLastError();
}

namespace {
// Translate the tile-local row to the original broadcast mask. No mask data
// is inspected by the host, and masked logits (including NaNs) are skipped.
__device__ __forceinline__ const bool* training_mask_row(TrainingBoolMask mask,
                                                        int row, int queries) {
    const int head=mask.head_offset+row/queries;
    return mask.data + int64_t(head/mask.heads)*mask.sb + int64_t(head%mask.heads)*mask.sh
        + int64_t(row%queries)*mask.sq;
}
// One row owns its GEMM output. Read the entire row before replacing any
// element. No saved or temporary logits/dP allocations are needed.
template<int Items, bool Causal, bool Project, bool Masked>
__global__ __launch_bounds__(threads) void training_rows(float* scores, const float* prob, int width, int queries,
                              TrainingBoolMask mask) {
    const int tid=threadIdx.x, lane=tid%32, group=tid/32;
    const int64_t base=int64_t(blockIdx.x)*width;
    const int query=blockIdx.x%queries;
    const bool* keep=Masked?training_mask_row(mask,blockIdx.x,queries):nullptr;
    float values[Items], cotangents[Items], maximum=-INFINITY;
    __shared__ float maxima[8], sums[8];
    bool invalid=false;
    #pragma unroll
    for (int i=0; i<Items; ++i) {
        int col=tid+i*threads;
        if (Project) {
            values[i]=col<width?prob[base+col]:0.f;
            cotangents[i]=col<width?scores[base+col]:0.f;
        } else {
            values[i]=col<width && (!Causal || col<=query) && (!Masked || keep[int64_t(col)*mask.sk])?scores[base+col]:-INFINITY;
            invalid=invalid || isnan(values[i]);
            maximum=fmaxf(maximum,values[i]);
        }
    }
    if (!Project) {
        // The canonical max is NaN-propagating, unlike fmaxf. Masked
        // future NaNs are excluded before the row reduction.
        bool any_nan=__syncthreads_or(invalid);
        maximum=group_max(maximum);
        if (lane==0) maxima[group]=maximum;
        __syncthreads();
        maximum=maxima[0];
        #pragma unroll
        for (int i=1; i<8; ++i) maximum=fmaxf(maximum,maxima[i]);
        if ((Causal || Masked) && maximum == -INFINITY) maximum=0.f;
        if (any_nan) maximum=NAN;
    }
    float total=0.f;
    #pragma unroll
    for (int i=0; i<Items; ++i) {
        if (Project) total+=values[i]*cotangents[i];
        else { values[i]=expf(values[i]-maximum); total+=values[i]; }
    }
    total=group_sum(total);
    if (lane==0) sums[group]=total;
    __syncthreads();
    total=sums[0];
    #pragma unroll
    for (int i=1; i<8; ++i) total+=sums[i];
    float denom=total==0.f?1.f:total;
    #pragma unroll
    for (int i=0; i<Items; ++i) {
        int col=tid+i*threads;
        if (col<width) scores[base+col]=Project?values[i]*(cotangents[i]-total):values[i]/denom;
    }
    return;
}

template<int Items,bool Causal,bool Project,bool Masked>
__global__ __launch_bounds__(threads) void training_paired_rows(float* scores,const float* prob,int rows,int width,int queries,
                                     TrainingBoolMask mask) {
    constexpr int RowThreads=128;
    constexpr int row_groups=RowThreads/32;
    constexpr int block_rows=threads/RowThreads;
    const int row_in_block=threadIdx.x/RowThreads;
    const int tid=threadIdx.x%RowThreads,lane=tid%32,group=tid/32;
    const int row=int(blockIdx.x)*block_rows+row_in_block;
    const bool active=row<rows;
    const int64_t base=int64_t(row)*width;
    const int query=row%queries;
    const bool* keep=Masked&&active?training_mask_row(mask,row,queries):nullptr;
    float values[Items],cotangents[Items],maximum=-INFINITY;
    __shared__ float maxima[block_rows][row_groups],sums[block_rows][row_groups];
    __shared__ int invalids[block_rows][row_groups];
    bool invalid=false;
    #pragma unroll
    for(int i=0;i<Items;++i) {
        int col=tid+i*RowThreads;
        if(Project) {
            values[i]=active&&col<width?prob[base+col]:0.f;
            cotangents[i]=active&&col<width?scores[base+col]:0.f;
        } else {
            values[i]=active&&col<width&&(!Causal||col<=query)&&(!Masked||keep[int64_t(col)*mask.sk])?scores[base+col]:-INFINITY;
            invalid=invalid||isnan(values[i]);
            maximum=fmaxf(maximum,values[i]);
        }
    }
    if(!Project) {
        // All wavefront lanes belong to one row for either wave size, since
        // each row contains at least 64 lanes and wave64 divides RowThreads.
        bool group_invalid=__any(invalid);
        maximum=group_max(maximum);
        if(!lane){maxima[row_in_block][group]=maximum;invalids[row_in_block][group]=group_invalid;}
        __syncthreads();
        maximum=maxima[row_in_block][0];
        bool any_nan=invalids[row_in_block][0];
        #pragma unroll
        for(int i=1;i<row_groups;++i) {
            maximum=fmaxf(maximum,maxima[row_in_block][i]);
            any_nan=any_nan||invalids[row_in_block][i];
        }
        if((Causal || Masked) && maximum == -INFINITY)maximum=0.f;
        if(any_nan)maximum=NAN;
    }
    float total=0.f;
    #pragma unroll
    for(int i=0;i<Items;++i){
        if(Project)total+=values[i]*cotangents[i];
        else {values[i]=expf(values[i]-maximum);total+=values[i];}
    }
    total=group_sum(total);
    if(!lane)sums[row_in_block][group]=total;
    __syncthreads();
    total=sums[row_in_block][0];
    #pragma unroll
    for(int i=1;i<row_groups;++i)total+=sums[row_in_block][i];
    const float denom=total==0.f?1.f:total;
    #pragma unroll
    for(int i=0;i<Items;++i){
        int col=tid+i*RowThreads;
        if(active&&col<width)scores[base+col]=Project?values[i]*(cotangents[i]-total):values[i]/denom;
    }
    return;
}


// A whole wave owns each score row. Unlike the paired-row kernel this
// variant does not exchange max/sum/NaN state through LDS or block barriers.
template<int Items, bool Causal, bool Project, bool Masked, bool Vectorized>
__global__ __launch_bounds__(threads) void training_wave_rows(float* scores, const float* prob, int rows,
                                  int width, int queries, TrainingBoolMask mask) {
    constexpr int Wave = 64;
    const int lane = threadIdx.x % Wave;
    const int row = int(blockIdx.x) * (threads / Wave) + threadIdx.x / Wave;
    if (row >= rows) return;
    const int64_t base = int64_t(row) * width;
    const int query = Causal ? row % queries : 0;
    const bool* keep = Masked ? training_mask_row(mask,row,queries) : nullptr;
    float val[Items], grad[Items];
    float maxval = -INFINITY;
    bool invalid = false;
    using Vec = float __attribute__((ext_vector_type(Items)));
    if constexpr (Vectorized) {
        auto input = reinterpret_cast<const Vec*>((Project ? prob : scores) + base)[lane];
        auto upstream = Project ? reinterpret_cast<const Vec*>(scores+base)[lane] : Vec{};
        #pragma unroll
        for (int i=0;i<Items;++i) {
            const int col=lane*Items+i;
            val[i]=(!Causal || col<=query) && (!Masked || keep[int64_t(col)*mask.sk]) ? input[i] : -INFINITY;
            grad[i]=upstream[i];
        }
    } else {
        #pragma unroll
        for (int i=0;i<Items;++i) {
            const int col=lane+i*Wave;
            if (Project) {
                val[i]=col<width?prob[base+col]:0.f;
                grad[i]=col<width?scores[base+col]:0.f;
            } else {
                val[i]=col<width && (!Causal || col<=query) && (!Masked || keep[int64_t(col)*mask.sk]) ? scores[base+col] : -INFINITY;
            }
        }
    }
    if (!Project) {
        #pragma unroll
        for (int i=0;i<Items;++i) {
            invalid=invalid || isnan(val[i]);
            maxval=fmaxf(maxval,val[i]);
        }
        for (int s=Wave/2;s;s>>=1) maxval=fmaxf(maxval,__shfl_down(maxval,s,Wave));
        maxval=__shfl(maxval,0,Wave);
        if ((Causal || Masked) && maxval == -INFINITY) maxval=0.f;
        if (__any(invalid)) maxval=NAN;
    }
    float total=0.f;
    #pragma unroll
    for (int i=0;i<Items;++i) {
        if (Project) total+=val[i]*grad[i];
        else {val[i]=expf(val[i]-maxval); total+=val[i];}
    }
    for (int s=Wave/2;s;s>>=1) total+=__shfl_down(total,s,Wave);
    total=__shfl(total,0,Wave);
    // In normalization a finite, nonempty row sums to at least exp(0)=1
    // and at most width. An all-masked zero sum normalizes to zero while NaN sums propagate.
    const float inv=Project ? 0.f : (total==0.f ? 0.f : __frcp_rn(total));
    Vec result{};
    #pragma unroll
    for (int i=0;i<Items;++i) {
        const float out=Project?val[i]*(grad[i]-total):val[i]*inv;
        if constexpr (Vectorized) result[i]=out;
        else if (lane+i*Wave<width) scores[base+lane+i*Wave]=out;
    }
    if constexpr (Vectorized) reinterpret_cast<Vec*>(scores+base)[lane]=result;
    return;
}

template<bool Causal, bool Project, bool Masked>
hipError_t launch_training(float* scores, const float* p, int rows, int width,
                           int queries, hipStream_t stream, TrainingBoolMask mask,
                           bool wave64_rows) {
    // Short rows in large FP32 tiles benefit from a single wave per row;
    // the long projection needs more lanes and retains the existing plan.
    if (wave64_rows && rows >= 3072 && width > 64 && width <= (Project ? 128 : 256)) {
        const int blocks = (rows + 3) / 4;
        const auto bits = reinterpret_cast<uintptr_t>(scores) | reinterpret_cast<uintptr_t>(p);
        #define WAVE_ROWS(Items, Vectorized) training_wave_rows<Items,Causal,Project,Masked,Vectorized> \
            <<<blocks,threads,0,stream>>>(scores,p,rows,width,queries,mask)
        if (width == 128 && !(bits & 7)) WAVE_ROWS(2,true);
        else if (width <= 128) WAVE_ROWS(2,false);
        else if (!Project && width == 256 && !(bits & 15)) WAVE_ROWS(4,true);
        else if (!Project && width <= 192) WAVE_ROWS(3,false);
        else if (!Project) WAVE_ROWS(4,false);
        #undef WAVE_ROWS
        return hipGetLastError();
    }
    // Two warp-pairs per block give short/medium rows more useful lanes
    // without serializing the longer projection. Each half-block owns its
    // complete row; the last partial block still participates in barriers.
    if(width<=256 || (!Project && width<=512)) {
        const int blocks=(rows+1)/2;
        if(width<=128) training_paired_rows<1,Causal,Project,Masked><<<blocks,threads,0,stream>>>(scores,p,rows,width,queries,mask);
        else if(width<=256) training_paired_rows<2,Causal,Project,Masked><<<blocks,threads,0,stream>>>(scores,p,rows,width,queries,mask);
        else training_paired_rows<4,Causal,Project,Masked><<<blocks,threads,0,stream>>>(scores,p,rows,width,queries,mask);
        return hipGetLastError();
    }
    #define TRAIN_ROWS(N) training_rows<N,Causal,Project,Masked><<<rows,threads,0,stream>>>(scores,p,width,queries,mask)
    if (width<=256) TRAIN_ROWS(1);
    else if (width<=512) TRAIN_ROWS(2);
    else if (width<=768) TRAIN_ROWS(3);
    else if (width<=1024) TRAIN_ROWS(4);
    else if (width<=2048) TRAIN_ROWS(8);
    else TRAIN_ROWS(16);
    #undef TRAIN_ROWS
    return hipGetLastError();
}
} // namespace

hipError_t hip_sdpa_training_rows(float* scores, const float* p, int rows, int width,
                                  int queries, bool causal, hipStream_t stream,
                                  TrainingBoolMask mask, bool wave64_rows) {
    if (width<=0 || width>4096 || queries<=0 || rows<=0) return hipErrorInvalidValue;
    if (p) return launch_training<false,true,false>(scores,p,rows,width,queries,stream,{},wave64_rows);
    if (mask.data) {
        if (mask.heads<=0 || mask.head_offset<0) return hipErrorInvalidValue;
        return causal?launch_training<true,false,true>(scores,p,rows,width,queries,stream,mask,wave64_rows)
                     :launch_training<false,false,true>(scores,p,rows,width,queries,stream,mask,wave64_rows);
    }
    return causal?launch_training<true,false,false>(scores,p,rows,width,queries,stream,{},wave64_rows)
                 :launch_training<false,false,false>(scores,p,rows,width,queries,stream,{},wave64_rows);
}

namespace {
constexpr int pack_threads=256;
struct TrainingPackLayout {
    TrainingPackOperand operands[4];
    int ends[4];
    int lanes[4];
    int channel_shift[4];
    int heads, offset;
};
template<class T, int N> struct alignas(N*sizeof(T)) TrainingPack { T elements[N]; };

template<class T, int N>
__device__ __forceinline__ void pack_operand(const TrainingPackOperand& op, int block,
                                             int batch, int head, int output_head, int channel_shift) {
    const int extent=op.length*op.channels;
    const int index=(block*pack_threads+threadIdx.x)*N;
    if(index>=extent)return;
    int64_t element=index;
    // Heads/batches can be interleaved even if the inner matrix is dense.
    if(op.sd!=1 || op.sl!=op.channels) {
        if (channel_shift >= 0) {
            const int channel=index & (op.channels-1);
            element=int64_t(index >> channel_shift)*op.sl+int64_t(channel)*op.sd;
        } else {
            const int token=index/op.channels;
            element=int64_t(token)*op.sl+int64_t(index-token*op.channels)*op.sd;
        }
    }
    const T* __restrict__ source=static_cast<const T*>(op.source)+batch*op.sb+head*op.sh;
    float* __restrict__ output=op.output+int64_t(output_head)*extent+index;
    if constexpr (N > 1) {
        const auto values=*reinterpret_cast<const TrainingPack<T,N>*>(source+element);
        #pragma unroll
        for (int i=0; i<N; i+=4) {
            float4 got{float(values.elements[i]), float(values.elements[i+1]),
                       float(values.elements[i+2]), float(values.elements[i+3])};
            if(op.scale!=1.f){got.x*=op.scale;got.y*=op.scale;got.z*=op.scale;got.w*=op.scale;}
            *reinterpret_cast<float4*>(output+i)=got;
        }
    } else {
        const float value=static_cast<float>(source[element]);
        *output=op.scale==1.f?value:value*op.scale;
    }
    return;
}

template<class T>
__device__ __forceinline__ void pack_training_tile(const TrainingPackOperand& op, int block,
                                                   int batch, int head, int output_head,
                                                   int lanes, int channel_shift) {
    if constexpr (sizeof(T) == 2) {
        if (lanes == 8) {
            pack_operand<T,8>(op,block,batch,head,output_head,channel_shift);
            return;
        }
    }
    if (lanes == 4) pack_operand<T,4>(op,block,batch,head,output_head,channel_shift);
    else pack_operand<T,1>(op,block,batch,head,output_head,channel_shift);
    return;
}

__global__ __launch_bounds__(pack_threads) void training_prepare(const TrainingPackLayout layout) {
    const int output_head=blockIdx.x/layout.ends[3],tile=blockIdx.x%layout.ends[3];
    int kind=tile<layout.ends[0]?0:tile<layout.ends[1]?1:tile<layout.ends[2]?2:3;
    int block=kind?tile-layout.ends[kind-1]:tile;
    int source_head=layout.offset+output_head;
    int batch=source_head/layout.heads,head=source_head%layout.heads;
    const auto& op=layout.operands[kind];
    const int lanes=layout.lanes[kind], shift=layout.channel_shift[kind];
    switch(op.dtype) {
        case SdpaStorage::Float32: pack_training_tile<float>(op,block,batch,head,output_head,lanes,shift); break;
        case SdpaStorage::Float16: pack_training_tile<__half>(op,block,batch,head,output_head,lanes,shift); break;
        case SdpaStorage::BFloat16: pack_training_tile<hip_bfloat16>(op,block,batch,head,output_head,lanes,shift); break;
    }
    return;
}
}
hipError_t hip_sdpa_training_prepare(TrainingPackOperand q, TrainingPackOperand k,
    TrainingPackOperand v, TrainingPackOperand dy,int h,int offset,int count,hipStream_t stream) {
    TrainingPackLayout layout{{q,k,v,dy},{},{},{},h,offset};
    int blocks=0;
    for(int i=0;i<4;++i) {
        const auto& op=layout.operands[i];
        if(op.source) {
            const int bytes=op.dtype==SdpaStorage::Float32?4:2;
            const auto aligned = [&](int n) {
                return op.sd==1 && op.channels%n==0 && op.sl%n==0 &&
                    op.sb%n==0 && op.sh%n==0 && uintptr_t(op.source)%(n*bytes)==0 &&
                    uintptr_t(op.output)%16==0;
            };
            layout.lanes[i]=bytes==2 && aligned(8)?8:aligned(4)?4:1;
            const unsigned channels=op.channels;
            layout.channel_shift[i]=channels && !(channels & (channels-1)) ? __builtin_ctz(channels) : -1;
            const int span=pack_threads*layout.lanes[i];
            blocks+=(op.length*op.channels+span-1)/span;
        }
        layout.ends[i]=blocks;
    }
    if(!blocks || count<=0)return hipSuccess;
    training_prepare<<<dim3(blocks*count),pack_threads,0,stream>>>(layout);
    return hipGetLastError();
}
namespace {
__device__ void store_training_result(const TrainingResult& out, int64_t i) {
    const float input = out.source[i];
    const float value = out.scale == 1.f ? input : input * out.scale;
    switch (out.dtype) {
        case SdpaStorage::Float32: static_cast<float*>(out.output)[i] = value; break;
        case SdpaStorage::Float16: static_cast<__half*>(out.output)[i] = __half(value); break;
        case SdpaStorage::BFloat16: static_cast<hip_bfloat16*>(out.output)[i] = hip_bfloat16(value); break;
    }
}

__global__ void finish_training(TrainingResult q, TrainingResult k, TrainingResult v) {
    const int64_t end = q.elements + k.elements + v.elements;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
            i < end; i += int64_t(gridDim.x) * blockDim.x) {
        if (i < q.elements) store_training_result(q, i);
        else if (i < q.elements + k.elements) store_training_result(k, i - q.elements);
        else store_training_result(v, i - q.elements - k.elements);
    }
    return;
}
}

hipError_t hip_sdpa_training_finish(TrainingResult q, TrainingResult k, TrainingResult v,
    hipStream_t stream) {
    const int blocks = int(std::min<int64_t>((q.elements + k.elements + v.elements
        + threads - 1) / threads, 65536));
    if (blocks) finish_training<<<blocks, threads, 0, stream>>>(q, k, v);
    return blocks ? hipGetLastError() : hipSuccess;
}

} // namespace jittor
