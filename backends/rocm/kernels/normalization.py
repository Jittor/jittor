"""Native HIP inference group and layer normalization with FP32 statistics."""
from functools import lru_cache
import math
import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs
from jittor.nn.functional.activation import offer_activation

from .rms_norm_training import _dense, _forward, _row_contract


_HEADER = r'''#include <hip/hip_runtime.h>
    template<class T> __device__ static T hip_norm_sum(T value,T* scratch) {
        int tid=threadIdx.x;
        scratch[tid]=value;__syncthreads();
        for(int s=128;s;s>>=1) {
            if(tid<s)scratch[tid]+=scratch[tid+s];
            __syncthreads();
        }
        value=scratch[0];__syncthreads();return value;
    }
    // Every logical subgroup writes one partial. The second barrier keeps
    // all readers safe when the caller immediately reuses the scratch.
    __device__ static float hip_norm_cached_sum(float value,float* scratch) {
        int tid=threadIdx.x,lane=tid%32,group=tid/32;
        for(int offset=16;offset;offset>>=1)value+=__shfl_down(value,offset,32);
        if(!lane)scratch[group]=value;
        __syncthreads();
        value=((scratch[0]+scratch[1])+(scratch[2]+scratch[3]))+
              ((scratch[4]+scratch[5])+(scratch[6]+scratch[7]));
        __syncthreads();return value;
    }
'''

_LAYER_VECTOR = r'''
    // Aligned rows: cache 16-byte packs in registers for both moments and
    // the affine pass. The tile size is bounded to limit VGPR pressure.
    template<class T, int N> struct alignas(N*sizeof(T)) HipLayerPack { T a[N]; };
    template<int Threads, bool MAX=false> __device__ static float hip_layer_vector_reduce(float value,float* scratch) {
        const int wave=warpSize;
        for(int d=wave/2;d;d/=2) {
            float other=__shfl_down(value,d,wave);
            value=MAX?fmaxf(value,other):value+other;
        }
        if(threadIdx.x%wave==0)scratch[threadIdx.x/wave]=value;
        __syncthreads();
        value=scratch[0];
        #pragma unroll
        for(int w=1;w<Threads/wave;w++)value=MAX?fmaxf(value,scratch[w]):value+scratch[w];
        __syncthreads();
        return value;
    }
    template<class T, int Threads, int Items, int N> __global__ __launch_bounds__(Threads)
    static void hip_layer_vector(const T* __restrict__ x,T* __restrict__ y,
            const T* __restrict__ weight,const T* __restrict__ bias,unsigned width,float eps) {
        using Pack = HipLayerPack<T,N>;
        const unsigned tid=threadIdx.x,packs=width/N;
        const size_t base=(size_t)blockIdx.x*packs;
        const auto* xp=reinterpret_cast<const Pack*>(x)+base;
        auto* yp=reinterpret_cast<Pack*>(y)+base;
        __shared__ float scratch[Threads/32];
        float centered[Items][N];
        const float anchor=float(xp[0].a[0]);
        float sum=0.f;
        #pragma unroll
        for(int i=0;i<Items;i++) {
            unsigned j=tid+i*Threads;
            if(j<packs) {
                Pack values=xp[j];
                #pragma unroll
                for(int k=0;k<N;k++) {centered[i][k]=float(values.a[k])-anchor;sum+=centered[i][k];}
            }
        }
        float mean=hip_layer_vector_reduce<Threads>(sum,scratch)/width,variance=0.f;
        #pragma unroll
        for(int i=0;i<Items;i++) if(tid+i*Threads<packs) {
            #pragma unroll
            for(int k=0;k<N;k++) {float d=centered[i][k]-mean;variance+=d*d;}
        }
        variance=hip_layer_vector_reduce<Threads>(variance,scratch)/width;
        // Reload only on exceptional rows, where subtracting the anchor or
        // squaring may overflow. Retain the existing scaled FP32 recovery.
        if(!isfinite(mean)||!isfinite(variance)) {
            float magnitude=0.f;
            #pragma unroll
            for(int i=0;i<Items;i++) if(tid+i*Threads<packs) {
                Pack values=xp[tid+i*Threads];
                #pragma unroll
                for(int k=0;k<N;k++)magnitude=fmaxf(magnitude,fabsf(float(values.a[k])));
            }
            magnitude=hip_layer_vector_reduce<Threads,true>(magnitude,scratch);
            sum=0.f;
            #pragma unroll
            for(int i=0;i<Items;i++) if(tid+i*Threads<packs) {
                Pack values=xp[tid+i*Threads];
                #pragma unroll
                for(int k=0;k<N;k++) {centered[i][k]=float(values.a[k])/magnitude;sum+=centered[i][k];}
            }
            mean=hip_layer_vector_reduce<Threads>(sum,scratch)/width;
            variance=0.f;
            #pragma unroll
            for(int i=0;i<Items;i++) if(tid+i*Threads<packs) {
                #pragma unroll
                for(int k=0;k<N;k++) {float d=centered[i][k]-mean;variance+=d*d;}
            }
            variance=hip_layer_vector_reduce<Threads>(variance,scratch)/width;
            eps=(eps/magnitude)/magnitude;
        }
        const float inverse=rsqrtf(variance+eps);
        #pragma unroll
        for(int i=0;i<Items;i++) if(tid+i*Threads<packs) {
            unsigned j=tid+i*Threads;
            Pack w=reinterpret_cast<const Pack*>(weight)[j];
            Pack b=reinterpret_cast<const Pack*>(bias)[j],out;
            #pragma unroll
            for(int k=0;k<N;k++)
                out.a[k]=T((centered[i][k]-mean)*inverse*float(w.a[k])+float(b.a[k]));
            yp[j]=out;
        }
        return;
    }
'''


_LAYER_HEADER = _HEADER + _LAYER_VECTOR

def _supported(x, weight, bias, eps):
    values = (x, weight, bias)
    return (isinstance(x, jt.Var) and dtype_name(x.dtype) in ('float32', 'float16', 'bfloat16')
            and not jt.flags.amp_reg and not _output_requires_grad(*values)
            and all(v.dtype == x.dtype if isinstance(v, jt.Var)
                    else type(v) in (int, float) and math.isfinite(v)
                    for v in (weight, bias))
            and type(eps) in (int, float) and math.isfinite(eps) and eps > 0)


def _wide_group_norm_eligible(x, num_groups, weight, bias, eps):
    if not _supported(x, weight, bias, eps) or x.ndim < 2:
        return False
    if type(num_groups) is not int or num_groups <= 0 or x.shape[1] % num_groups:
        return False
    width = math.prod(x.shape[1:]) // num_groups
    rows = x.shape[0] * num_groups
    return (0 < rows <= 32 and width >= 262144 and width <= 2147483647
            and all(not isinstance(v, jt.Var) or tuple(v.shape) == (x.shape[1],)
                    for v in (weight, bias)))


def supports_group_norm(x, num_groups, weight=1, bias=0, eps=1e-5):
    if not _supported(x, weight, bias, eps) or x.ndim < 2:
        return False
    if type(num_groups) is not int or num_groups <= 0 or x.shape[1] % num_groups:
        return False
    width = math.prod(x.shape[1:]) // num_groups
    rows = x.shape[0] * num_groups
    if 0 < rows <= 32 and width >= 262144:
        return all(not isinstance(v, jt.Var) or tuple(v.shape) == (x.shape[1],)
                   for v in (weight, bias))
    return (0 < width <= 1048576 and rows <= 2147483647
            and all(not isinstance(v, jt.Var) or tuple(v.shape) == (x.shape[1],)
                    for v in (weight, bias)))


def supports_layer_norm(x, normalized_shape, weight=1, bias=0, eps=1e-5, **kwargs):
    if not _supported(x, weight, bias, eps):
        return False
    shape = tuple(normalized_shape)
    width = math.prod(shape)
    return (0 < len(shape) <= x.ndim and tuple(x.shape[-len(shape):]) == shape
            and 0 < width <= 1048576 and x.numel() // width <= 2147483647
            and all(not isinstance(v, jt.Var) or tuple(v.shape) == shape
                    for v in (weight, bias)))


@lru_cache(maxsize=128)
def _source(kind, extent, eps, scale, shift, act):
    # Runtime dimensions keep model shapes on the same compiled kernel.
    if kind == 'group':
        dimensions = f'''long long spatial=1;
        for (int d=2;d<in0->shape.size();d++) spatial*=in0->shape[d];
        long long channels=in0->shape[1],width=channels/{extent}*spatial;
        long long rows=in0->shape[0]*{extent};'''
        affine_index = '(base+j)/spatial%channels'
    else:
        dimensions = f'''long long width=1;
        for (int d=in0->shape.size()-{extent};d<in0->shape.size();d++) width*=in0->shape[d];
        long long rows=in0->num/width,spatial=1,channels=1;'''
        affine_index = 'j'
    args = ''
    pointers = 'in0_p,out0_p'
    affine = ''
    for name,value in [('scale', scale), ('shift', shift)]:
        if value == 'tensor':
            index = 1 + (name == 'shift' and scale == 'tensor')
            args += f',const in{index}_type* {name}'
            pointers += f',in{index}_p'
            affine += f'float {name}_value=float({name}[{affine_index}]);'
        else:
            affine += f'float {name}_value={float(value):.9e}f;'
    apply = 'value = value * scale_value + shift_value;'
    if act == 'silu':
        # Preserve the standalone normalization's output rounding before
        # applying the activation, including FP16/BF16 inputs.
        apply += 'value = float(out0_type(value)); value = value / (1.f + expf(-value));'
    sum_func = 'hip_norm_cached_sum' if kind == 'layer' else 'hip_norm_sum'
    moments = r'''
        // Subtract an anchor before summing: a large common offset must not
        // round away a small variance, nor round the mean back onto the input.
        float anchor=float(x[base]),sum=0.f;
        for(long long j=tid;j<width;j+=256)sum+=float(x[base+j])-anchor;
        float mean=%(sum_func)s(sum,scratch)/width;
        float variance=0.f;
        for(long long j=tid;j<width;j+=256) {
            float d=(float(x[base+j])-anchor)-mean;variance+=d*d;
        }
        variance=%(sum_func)s(variance,scratch)/width;
    ''' % dict(sum_func=sum_func)
    apply_loop = r'''
            for(long long j=tid;j<width;j+=256) {
                float value=((float(x[base+j])-anchor)-mean)*inverse;
                %(affine)s
                %(apply)s
                y[base+j]=out0_type(value);
            }
    ''' % dict(affine=affine,apply=apply)
    kernel = r'''
    __global__ __launch_bounds__(256) static void %(kernel_name)s(const in0_type* x,out0_type* y%(args)s,
            long long width,long long spatial,long long channels) {
        const long long base=(long long)blockIdx.x*width;
        const int tid=threadIdx.x;
        __shared__ float scratch[256];
        %(moments)s
        if(isfinite(mean)&&isfinite(variance)) {
            float inverse=rsqrtf(variance+%(eps).9ef);
            %(apply_loop)s
        } else {
            // Scale exceptional rows before the reductions: even opposite
            // finite FP32 extremes must normalize without overflowing. This
            // uses FP32 throughout and needs no backend FP64 capability.
            float magnitude=0.f;
            for(long long j=tid;j<width;j+=256)magnitude=fmaxf(magnitude,fabsf(float(x[base+j])));
            scratch[tid]=magnitude;__syncthreads();
            for(int s=128;s;s>>=1) {
                if(tid<s)scratch[tid]=fmaxf(scratch[tid],scratch[tid+s]);
                __syncthreads();
            }
            magnitude=scratch[0];__syncthreads();
            float sum=0.f;
            for(long long j=tid;j<width;j+=256)sum+=float(x[base+j])/magnitude;
            float m=%(sum_func)s(sum,scratch)/width,v=0.f;
            for(long long j=tid;j<width;j+=256) {
                float d=float(x[base+j])/magnitude-m;v+=d*d;
            }
            float inverse=rsqrtf(%(sum_func)s(v,scratch)/width+(%(eps).9ef/magnitude)/magnitude);
            for(long long j=tid;j<width;j+=256) {
                float value=(float(x[base+j])/magnitude-m)*inverse;
                %(affine)s
                %(apply)s
                y[base+j]=out0_type(value);
            }
        }
        return;
    }
    '''
    common = dict(args=args,eps=eps,affine=affine,apply=apply)
    source = kernel % dict(common,kernel_name='hip_norm',sum_func=sum_func,
                           moments=moments,apply_loop=apply_loop)
    launch = f"hip_norm<<<rows,256>>>({pointers},width,spatial,channels);"
    if kind == 'layer':
        cached_moments = r'''
        // Keep a bounded tile of centered inputs in registers for both
        // variance and apply.
        float anchor=float(x[base]),sum=0.f;
        float centered[%(items)d];
        #pragma unroll
        for(int i=0;i<%(items)d;i++) {
            int j=tid+i*256;
            centered[i]=j<width?float(x[base+j])-anchor:0.f;
            sum+=centered[i];
        }
        float mean=hip_norm_cached_sum(sum,scratch)/width;
        float variance=0.f;
        #pragma unroll
        for(int i=0;i<%(items)d;i++) {
            int j=tid+i*256;
            if(j<width){float d=centered[i]-mean;variance+=d*d;}
        }
        variance=hip_norm_cached_sum(variance,scratch)/width;
        '''
        cached_apply = r'''
            #pragma unroll
            for(int i=0;i<%(items)d;i++) {
                int j=tid+i*256;
                if(j<width) {
                    float value=(centered[i]-mean)*inverse;
                    %(affine)s
                    %(apply)s
                    y[base+j]=out0_type(value);
                }
            }
        '''
        # Cache wider layer rows even when the affine terms are scalar or
        # pointers are unaligned. Bound the per-lane tile to sixteen values.
        for items in (4, 8, 16):
            source += kernel % dict(common, kernel_name='hip_norm_cached' if items == 4 else f'hip_norm_cached_{items}',
                                    sum_func='hip_norm_cached_sum',
                                    moments=cached_moments % dict(items=items),
                                    apply_loop=cached_apply % dict(items=items, affine=affine, apply=apply))
        launch = (f"if(rows>=64 && width>=256 && width<=1024) "
                  f"hip_norm_cached<<<rows,256>>>({pointers},width,spatial,channels); "
                  f"else if(rows>=64 && width>1024 && width<=2048) "
                  f"hip_norm_cached_8<<<rows,256>>>({pointers},width,spatial,channels); "
                  f"else if(rows>=64 && width>2048 && width<=4096) "
                  f"hip_norm_cached_16<<<rows,256>>>({pointers},width,spatial,channels); "
                  f"else {launch}")
        if scale == 'tensor' and shift == 'tensor':
            # CodeOp supplies dense inputs; check actual runtime alignment, as
            # an offset view (or a replay-bound input) may have a different
            # address. The ordinary cached path handles all other inputs.
            launch = (
                "if(rows>=64 && width>=256 && width<=4096 && width%(16/sizeof(in0_type))==0 "
                "&& ((reinterpret_cast<size_t>(in0_p)|reinterpret_cast<size_t>(in1_p)"
                "|reinterpret_cast<size_t>(in2_p)|reinterpret_cast<size_t>(out0_p))&15)==0) {"
                "constexpr int pack=16/sizeof(in0_type); "
                f"if(width<=128*pack) hip_layer_vector<in0_type,128,1,pack><<<rows,128>>>(in0_p,out0_p,in1_p,in2_p,width,{eps:.9e}f); "
                f"else if(width<=256*pack) hip_layer_vector<in0_type,256,1,pack><<<rows,256>>>(in0_p,out0_p,in1_p,in2_p,width,{eps:.9e}f); "
                f"else if(width<=512*pack) hip_layer_vector<in0_type,256,2,pack><<<rows,256>>>(in0_p,out0_p,in1_p,in2_p,width,{eps:.9e}f); "
                f"else hip_layer_vector<in0_type,256,4,pack><<<rows,256>>>(in0_p,out0_p,in1_p,in2_p,width,{eps:.9e}f); "
                "} else if(sizeof(in0_type)==2 && rows>=64 && width>=256 && width<=1024 && width%4==0 "
                "&& ((reinterpret_cast<size_t>(in0_p)|reinterpret_cast<size_t>(in1_p)"
                "|reinterpret_cast<size_t>(in2_p)|reinterpret_cast<size_t>(out0_p))&7)==0) "
                f"hip_layer_vector<in0_type,256,1,4><<<rows,256>>>(in0_p,out0_p,in1_p,in2_p,width,{eps:.9e}f); "
                f"else {launch}")
        # Many short rows run one logical 32-lane group per row. Four
        # cached elements per lane eliminate repeated reads, and independent
        # groups avoid the block reductions. For narrow data, limit this
        # schedule to at most two values per lane; wider rows retain the
        # existing block schedule.
        short_kernel = r'''
    __global__ __launch_bounds__(256) static void hip_norm_short(const in0_type* x,out0_type* y%(args)s,
            long long rows,long long width) {
        // Use logical groups of 32 on both wave32 and wave64 ROCm devices.
        // Each independent subgroup handles a row, with no block-wide shared
        // reduction.
        constexpr unsigned group=32;
        const unsigned lane=threadIdx.x%%group;
        const long long row=(long long)blockIdx.x*(blockDim.x/group)+threadIdx.x/group;
        if(row>=rows)return;
        const long long base=row*width;
        // Up to four cached inputs for a 32-lane group. The caller admits
        // widths <= 128. Shuffle reductions retain the two-pass centered
        // calculation and never cross the logical subgroup boundary.
        const float anchor=float(x[base]);
        float raw[4],centered[4],term[4];
        #pragma unroll
        for(int i=0;i<4;i++) {
            const unsigned j=lane+i*group;
            raw[i]=j<width?float(x[base+j]):0.f;
            centered[i]=j<width?raw[i]-anchor:0.f;
            term[i]=centered[i];
        }
        float mean=(term[0]+term[2])+(term[1]+term[3]);
        for(unsigned d=group/2;d;d>>=1)mean+=__shfl_down(mean,d,group);
        mean=__shfl(mean,0,group)/width;
        #pragma unroll
        for(int i=0;i<4;i++) {
            const unsigned j=lane+i*group;
            const float d=centered[i]-mean;
            term[i]=j<width?d*d:0.f;
        }
        float variance=(term[0]+term[2])+(term[1]+term[3]);
        for(unsigned d=group/2;d;d>>=1)variance+=__shfl_down(variance,d,group);
        variance=__shfl(variance,0,group)/width;
        const bool regular=isfinite(mean)&&isfinite(variance);
        float magnitude=1.f;
        if(!regular) {
            // Exceptional finite extremes and NaN/Inf rows use the same scaled
            // two-pass algorithm as the ordinary block path.
            magnitude=0.f;
            #pragma unroll
            for(int i=0;i<4;i++)magnitude=fmaxf(magnitude,fabsf(raw[i]));
            for(unsigned d=group/2;d;d>>=1)magnitude=fmaxf(magnitude,__shfl_down(magnitude,d,group));
            magnitude=__shfl(magnitude,0,group);
            #pragma unroll
            for(int i=0;i<4;i++) {
                const unsigned j=lane+i*group;
                centered[i]=j<width?raw[i]/magnitude:0.f;
            }
            mean=(centered[0]+centered[2])+(centered[1]+centered[3]);
            for(unsigned d=group/2;d;d>>=1)mean+=__shfl_down(mean,d,group);
            mean=__shfl(mean,0,group)/width;
            #pragma unroll
            for(int i=0;i<4;i++) {
                const unsigned j=lane+i*group;
                const float d=centered[i]-mean;
                term[i]=j<width?d*d:0.f;
            }
            variance=(term[0]+term[2])+(term[1]+term[3]);
            for(unsigned d=group/2;d;d>>=1)variance+=__shfl_down(variance,d,group);
            variance=__shfl(variance,0,group)/width;
        }
        const float inverse=rsqrtf(variance+(regular?%(eps).9ef:(%(eps).9ef/magnitude)/magnitude));
        #pragma unroll
        for(int i=0;i<4;i++) {
            const unsigned j=lane+i*group;
            if(j<width) {
                float value=(centered[i]-mean)*inverse;
                %(affine)s
                %(apply)s
                y[base+j]=out0_type(value);
            }
        }
        return;
    }
        ''' % common
        source += short_kernel
        launch = (f"if(rows>=4096 && width>=32 && width<=(sizeof(in0_type)==sizeof(float)?128:64)) "
                  f"hip_norm_short<<<((rows+7)/8),256>>>({pointers},rows,width); "
                  f"else {launch}")
    return source + dimensions + "\n" + "if(rows){" + launch + "CHECK(hipGetLastError()==hipSuccess);}\n"



def _normalize(x,weight,bias,eps,kind,extent,act=''):
    inputs=[x]
    spec=[]
    for value in (weight,bias):
        if isinstance(value,jt.Var):
            spec.append('tensor');inputs.append(value)
        else:spec.append(float(value))
    header = _LAYER_HEADER if kind == 'layer' and spec == ['tensor', 'tensor'] else _HEADER
    return _stop_grad_outputs(jt.code(x.shape,x.dtype,inputs,
        cuda_header=header,
        cuda_src=_source(kind,extent,float(eps),*spec,act)))


def _operand_stamps(*values):
    return tuple((v.var_ptr, v._saved_storage_version()) if isinstance(v, jt.Var) else v
                 for v in values)


_WIDE_GN_SPLITS = 16

_WIDE_GN_HEADER = r'''#include <hip/hip_runtime.h>
    struct __align__(16) WelfordState {
        float cnt;
        float mean;
        float m2;
        float scale;
    };
    __device__ static inline WelfordState welford_merge(WelfordState a, WelfordState b, float anchor) {
        if (a.cnt == 0.f) return b;
        if (b.cnt == 0.f) return a;
        // Rescale to the larger finite scale factor before merging so finite
        // FP32 extremes never overflow m2 even without hardware FP64.
        // Splits with scale==1 accumulated (x - anchor); restore anchor only
        // when merging with a scaled (scale > 1) split.
        float S = fmaxf(a.scale, b.scale);
        if (!isfinite(S) || S == 0.f) S = 1.f;
        float ra = a.scale / S, rb = b.scale / S;
        float ma = (S > 1.f && a.scale == 1.f ? a.mean + anchor : a.mean) * ra;
        float mb = (S > 1.f && b.scale == 1.f ? b.mean + anchor : b.mean) * rb;
        float qa = a.m2 * (ra * ra), qb = b.m2 * (rb * rb);
        float n = a.cnt + b.cnt;
        float d = mb - ma;
        float m = ma + d * (b.cnt / n);
        float q = qa + qb + (d * d) * (a.cnt * (b.cnt / n));
        return WelfordState{n, m, q, S};
    }
    __device__ static inline void welford_add(WelfordState& s, float v) {
        float n = s.cnt + 1.f;
        float d = v - s.mean;
        s.mean += d / n;
        s.m2 += d * (v - s.mean);
        s.cnt = n;
    }
    __device__ static inline void welford_add4(WelfordState& s, float x0, float x1, float x2, float x3) {
        float mb = ((x0 + x1) + (x2 + x3)) * 0.25f;
        float d0 = x0 - mb, d1 = x1 - mb, d2 = x2 - mb, d3 = x3 - mb;
        float qb = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
        float n = s.cnt + 4.f;
        float d = mb - s.mean;
        float frac = 4.f / n;
        s.mean += d * frac;
        s.m2 += qb + (d * d) * (s.cnt * frac);
        s.cnt = n;
    }
    __device__ static inline WelfordState welford_block_reduce(WelfordState s, WelfordState* scratch, float anchor) {
        const int tid = threadIdx.x;
        const int wave = warpSize;
        for (int off = wave / 2; off > 0; off >>= 1) {
            WelfordState o;
            o.cnt = __shfl_down(s.cnt, off, wave);
            o.mean = __shfl_down(s.mean, off, wave);
            o.m2 = __shfl_down(s.m2, off, wave);
            o.scale = __shfl_down(s.scale, off, wave);
            s = welford_merge(s, o, anchor);
        }
        if (tid % wave == 0) scratch[tid / wave] = s;
        __syncthreads();
        if (tid == 0) {
            WelfordState acc = scratch[0];
            int nw = blockDim.x / wave;
            for (int w = 1; w < nw; ++w) acc = welford_merge(acc, scratch[w], anchor);
            scratch[0] = acc;
        }
        __syncthreads();
        return scratch[0];
    }
    template<class T> __global__ __launch_bounds__(256)
    static void hip_wide_gn_stats(const T* __restrict__ x, WelfordState* __restrict__ stats,
            long long width, int splits) {
        const long long row = blockIdx.x;
        const int split = blockIdx.y;
        const long long base = row * width;
        const long long chunk = (((width + splits - 1) / splits) + 3) & ~3LL;
        const long long lo = (long long)split * chunk;
        const long long hi = lo + chunk < width ? lo + chunk : width;
        if (lo >= hi) {
            if (threadIdx.x == 0) stats[row * splits + split] = WelfordState{0.f, 0.f, 0.f, 1.f};
            return;
        }
        const int tid = threadIdx.x;
        __shared__ WelfordState scratch[8];

        // Subtract a shared finite anchor so large common offsets keep FP32 precision.
        const float raw0 = float(x[base]);
        const float anchor = (isfinite(raw0) && fabsf(raw0) <= 1e17f) ? raw0 : 0.f;
        WelfordState s{0.f, 0.f, 0.f, 1.f};
        float max_abs = 0.f;
        const bool vec4 = (sizeof(T) == 4) && ((reinterpret_cast<uintptr_t>(x + base) & 15) == 0)
                          && ((lo & 3) == 0) && ((hi & 3) == 0);
        if (vec4) {
            const long long p_lo = lo >> 2, p_hi = hi >> 2;
            const float4* __restrict__ xp4 = reinterpret_cast<const float4*>(x + base);
            for (long long p = p_lo + tid; p < p_hi; p += 256) {
                float4 v = xp4[p];
                max_abs = fmaxf(max_abs, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                welford_add4(s, v.x - anchor, v.y - anchor, v.z - anchor, v.w - anchor);
            }
        } else {
            for (long long j = lo + tid; j < hi; j += 256) {
                float v = float(x[base + j]);
                max_abs = fmaxf(max_abs, fabsf(v));
                welford_add(s, v - anchor);
            }
        }
        // Reduce max_abs too so extreme finite FP32 values trigger a scaled reread.
        for (int off = warpSize / 2; off > 0; off >>= 1)
            max_abs = fmaxf(max_abs, __shfl_down(max_abs, off, warpSize));
        __shared__ float max_s[8];
        if (tid % warpSize == 0) max_s[tid / warpSize] = max_abs;
        __syncthreads();
        if (tid == 0) {
            float m = max_s[0];
            for (int w = 1; w < blockDim.x / warpSize; ++w) m = fmaxf(m, max_s[w]);
            max_s[0] = m;
        }
        __syncthreads();
        const float bmax = max_s[0];
        if (bmax > 1e17f && isfinite(bmax)) {
            WelfordState sc{0.f, 0.f, 0.f, bmax};
            float inv = 1.f / bmax;
            for (long long j = lo + tid; j < hi; j += 256)
                welford_add(sc, float(x[base + j]) * inv);
            s = sc;
        }
        WelfordState res = welford_block_reduce(s, scratch, anchor);
        if (tid == 0) stats[row * splits + split] = res;
    }
'''


@lru_cache(maxsize=64)
def _wide_gn_apply_src(num_groups, eps, scale, shift, act, splits):
    args = ''
    pointers = 'in0_p,out0_p,reinterpret_cast<const WelfordState*>(in1_p)'
    affine = ''
    for name, value in [('scale', scale), ('shift', shift)]:
        if value == 'tensor':
            idx = 2 + (name == 'shift' and scale == 'tensor')
            args += f',const in{idx}_type* {name}'
            pointers += f',in{idx}_p'
            affine += f'float {name}_value=float({name}[c]);'
        else:
            affine += f'float {name}_value={float(value):.9e}f;'
    apply_op = 'value = value * scale_value + shift_value;'
    if act == 'silu':
        apply_op += 'value = float(out0_type(value)); value = value / (1.f + expf(-value));'
    apply_scalar = f'float value=((raw-eff_anchor)*inv_scale-mean)*inverse; {affine} {apply_op}'
    vec_body = '\n'.join([
        f'{{ float value=((v.{c}-eff_anchor)*inv_scale-mean)*inverse; float scale_value=ws; float shift_value=bs; {apply_op} out.{c}=value; }}'
        for c in ('x', 'y', 'z', 'w')
    ])
    w_load = 'float ws = float(scale[c]);' if scale == 'tensor' else f'float ws = {float(scale):.9e}f;'
    b_load = 'float bs = float(shift[c]);' if shift == 'tensor' else f'float bs = {float(shift):.9e}f;'
    kernel = f'''
    __global__ __launch_bounds__(256)
    static void hip_wide_gn_apply(const in0_type* __restrict__ x, out0_type* __restrict__ y,
            const WelfordState* __restrict__ stats{args},
            long long width, long long spatial, long long channels, int splits) {{
        const long long row = blockIdx.x;
        const int split = blockIdx.y;
        const long long base = row * width;
        const long long chunk = (((width + splits - 1) / splits) + 3) & ~3LL;
        const long long lo = (long long)split * chunk;
        const long long hi = lo + chunk < width ? lo + chunk : width;
        if (lo >= hi) return;
        const int tid = threadIdx.x;
        __shared__ float sh_mean, sh_inv, sh_inv_scale, sh_eff_anchor;
        if (tid < warpSize) {{
            const float raw0 = float(x[base]);
            const float anchor = (isfinite(raw0) && fabsf(raw0) <= 1e17f) ? raw0 : 0.f;
            WelfordState s{{0.f, 0.f, 0.f, 1.f}};
            for (int k = tid; k < splits; k += warpSize)
                s = welford_merge(s, stats[row * splits + k], anchor);
            for (int off = warpSize / 2; off > 0; off >>= 1) {{
                WelfordState o;
                o.cnt = __shfl_down(s.cnt, off, warpSize);
                o.mean = __shfl_down(s.mean, off, warpSize);
                o.m2 = __shfl_down(s.m2, off, warpSize);
                o.scale = __shfl_down(s.scale, off, warpSize);
                s = welford_merge(s, o, anchor);
            }}
            if (tid == 0) {{
                float S = s.scale;
                float var = s.m2 / s.cnt;
                sh_mean = s.mean;
                sh_inv_scale = (S == 1.f) ? 1.f : (1.f / S);
                sh_eff_anchor = (S == 1.f) ? anchor : 0.f;
                sh_inv = rsqrtf(var + (S == 1.f ? {eps:.9e}f : ({eps:.9e}f / S) / S));
            }}
        }}
        __syncthreads();
        const float mean = sh_mean, inverse = sh_inv, inv_scale = sh_inv_scale, eff_anchor = sh_eff_anchor;
        const bool vec4 = (sizeof(in0_type) == 4 && sizeof(out0_type) == 4)
                          && ((reinterpret_cast<uintptr_t>(x + base) | reinterpret_cast<uintptr_t>(y + base)) & 15) == 0
                          && ((lo & 3) == 0) && ((hi & 3) == 0) && ((spatial & 3) == 0);
        if (vec4) {{
            const float4* __restrict__ xp4 = reinterpret_cast<const float4*>(x + base);
            float4* __restrict__ yp4 = reinterpret_cast<float4*>(y + base);
            const unsigned p_lo = (unsigned)(lo >> 2), p_hi = (unsigned)(hi >> 2);
            const unsigned sp4 = (unsigned)(spatial >> 2), ch_u = (unsigned)channels;
            const unsigned base_sp = (unsigned)((base >> 2) / sp4);
            for (unsigned p = p_lo + tid; p < p_hi; p += 256) {{
                unsigned c = (base_sp + (p / sp4)) % ch_u;
                {w_load}
                {b_load}
                float4 v = xp4[p];
                float4 out;
                {vec_body}
                yp4[p] = out;
            }}
        }} else {{
            for (long long j = lo + tid; j < hi; j += 256) {{
                long long c = (base + j) / spatial % channels;
                float raw = float(x[base + j]);
                {apply_scalar}
                y[base + j] = out0_type(value);
            }}
        }}
    }}
    '''
    body = f'''
        long long spatial = 1;
        for (int d = 2; d < in0->shape.size(); d++) spatial *= in0->shape[d];
        long long channels = in0->shape[1], width = channels / {num_groups} * spatial;
        long long rows = in0->shape[0] * {num_groups};
        if (rows) {{
            dim3 grid((unsigned)rows, {splits});
            hip_wide_gn_apply<<<grid, 256>>>({pointers}, width, spatial, channels, {splits});
            CHECK(hipGetLastError() == hipSuccess);
        }}
    '''
    return kernel + body


def _wide_group_norm_stats(x, num_groups):
    rows = x.shape[0] * num_groups
    src = f'''
        long long spatial = 1;
        for (int d = 2; d < in0->shape.size(); d++) spatial *= in0->shape[d];
        long long channels = in0->shape[1], width = channels / {num_groups} * spatial;
        long long rows = in0->shape[0] * {num_groups};
        if (rows) {{
            dim3 grid((unsigned)rows, {_WIDE_GN_SPLITS});
            hip_wide_gn_stats<<<grid, 256>>>(in0_p, reinterpret_cast<WelfordState*>(out0_p), width, {_WIDE_GN_SPLITS});
            CHECK(hipGetLastError() == hipSuccess);
        }}
    '''
    return _stop_grad_outputs(jt.code((rows, _WIDE_GN_SPLITS, 4), 'float32', [x],
        cuda_header=_WIDE_GN_HEADER, cuda_src=src))


def _wide_group_norm(x, num_groups, weight, bias, eps, act, stats):
    inputs = [x, stats]
    spec = []
    for value in (weight, bias):
        if isinstance(value, jt.Var):
            spec.append('tensor'); inputs.append(value)
        else:
            spec.append(float(value))
    return _stop_grad_outputs(jt.code(x.shape, x.dtype, inputs,
        cuda_header=_WIDE_GN_HEADER,
        cuda_src=_wide_gn_apply_src(num_groups, float(eps), *spec, act, _WIDE_GN_SPLITS)))


def group_norm(x,num_groups,weight=1,bias=0,eps=1e-5):
    if not supports_group_norm(x,num_groups,weight,bias,eps):return None
    if _wide_group_norm_eligible(x,num_groups,weight,bias,eps):
        stats=_wide_group_norm_stats(x,num_groups)
        def build_wide(act):
            if act not in ('','silu'):return None
            return _wide_group_norm(x,num_groups,weight,bias,eps,act,stats)
        y=build_wide('')
        stamps=_operand_stamps(x,weight,bias)
        def activate_wide(act):
            if (not jt.flags.amp_reg and not _output_requires_grad(x,weight,bias)
                    and _operand_stamps(x,weight,bias)==stamps):
                return build_wide(act)
            return None
        offer_activation(y,activate_wide)
        return y
    def build(act):
        if act not in ('','silu'):return None
        return _normalize(x,weight,bias,eps,'group',num_groups,act)
    y=build('')
    stamps=_operand_stamps(x,weight,bias)
    def activate(act):
        if (not jt.flags.amp_reg and not _output_requires_grad(x,weight,bias)
                and _operand_stamps(x,weight,bias)==stamps):
            return build(act)
        return None
    offer_activation(y,activate)
    return y


def layer_norm(x,normalized_shape,weight=1,bias=0,eps=1e-5,**kwargs):
    if not supports_layer_norm(x,normalized_shape,weight,bias,eps):return None
    y = None
    if jt.code is jt._native_code:
        y = jt.core._rocm_eager_layer_norm(x, normalized_shape, weight, bias, eps)
    if y is None:
        y = _normalize(x,weight,bias,eps,'layer',len(normalized_shape))
    # Publish the same provenance as CUDA for the compat multiply/add
    # matcher. Nontrivial affine parameters must never be bypassed.
    if (len(normalized_shape) == 1 and x.ndim in (2, 3)
            and not isinstance(weight, jt.Var) and float(weight) == 1.0
            and not isinstance(bias, jt.Var) and float(bias) == 0.0):
        y._jt_plain_ln = (x, float(eps))
    return y


def _modulation_repeat(shape, mod_shape):
    if not mod_shape or mod_shape[-1] != shape[-1]:
        return None
    if math.prod(mod_shape[:-1]) == 1:
        return math.prod(shape[:-1])
    if mod_shape == shape:
        return 1
    if len(shape) == 3 and mod_shape == (shape[0], 1, shape[-1]):
        return shape[1]
    return None


def _modulation_storage(v, width, rows):
    """Resolve a uniformly pitched row view without materializing it."""
    strides = v._storage_strides()
    if strides[-1] != 1:
        return None
    pitch = width
    outer = 1
    for extent, stride in reversed(tuple(zip(v.shape[:-1], strides[:-1]))):
        if extent == 1:
            continue
        if outer == 1:
            pitch = stride
            if pitch < width:
                return None
        elif stride != outer * pitch:
            return None
        outer *= extent
    root = v
    while not root._storage_is_contiguous():
        parent = root._view_base_object()
        if parent is None and not root.is_finished and root._producer_is_view():
            parent = root._input(0)
        if parent is None or parent.var_ptr == root.var_ptr:
            return None
        root = parent
    offset = v._storage_offset() - root._storage_offset()
    if root.dtype != v.dtype or offset < 0 or offset + (rows - 1) * pitch + width > root.numel():
        return None
    return root, pitch, offset


def _modulated_contract(x, scale, shift, eps, output_dtype):
    if (not _row_contract(x, eps) or x.ndim not in (2, 3)
            or not isinstance(scale, jt.Var) or not isinstance(shift, jt.Var)
            or _output_requires_grad(x, scale, shift)):
        return None
    dt, mt = dtype_name(x.dtype), dtype_name(scale.dtype)
    if mt != dtype_name(shift.dtype):
        return None
    if output_dtype is None:
        if mt != dt:
            return None
    elif dt == 'float32' or mt not in (dt, 'float32') or output_dtype not in (dt, 'float32'):
        return None
    shape = tuple(x.shape)
    repeat = _modulation_repeat(shape, tuple(scale.shape))
    if repeat is None or repeat != _modulation_repeat(shape, tuple(shift.shape)):
        return None
    return repeat


def supports_modulated(x, scale, shift, eps, one_plus=True, ignore_consumer=None):
    return _modulated_contract(x, scale, shift, eps, None) is not None


def supports_modulated_mixed(x, scale, shift, eps, one_plus=True, *, output_dtype, ignore_consumer=None):
    return _modulated_contract(x, scale, shift, eps, output_dtype) is not None


def _modulated(x, scale, shift, eps, one_plus, output_dtype):
    repeat = _modulated_contract(x, scale, shift, eps, output_dtype)
    if repeat is None:
        return None
    width = int(x.shape[-1])
    rows = x.numel() // (width * repeat)
    weight, sw, woff = _modulation_storage(scale, width, rows) or (_dense(scale), width, 0)
    bias, sb, boff = _modulation_storage(shift, width, rows) or (_dense(shift), width, 0)
    data = dict(repeat=repeat, sw=sw, sb=sb, scale_offset=woff, shift_offset=boff,
                mixed=output_dtype is not None, one_plus=bool(one_plus))
    return _stop_grad_outputs(_forward(x, weight, bias, None, eps, centered=True,
                                      modulation=data, output_dtype=output_dtype)[0])


def modulated_layer_norm(x, scale, shift, eps, one_plus=True, ignore_consumer=None):
    return _modulated(x, scale, shift, eps, one_plus, None)


def modulated_layer_norm_mixed(x, scale, shift, eps, one_plus=True, *, output_dtype, ignore_consumer=None):
    return _modulated(x, scale, shift, eps, one_plus, output_dtype)
