// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: 
//     Dun Liang <randonlang@gmail.com>
//     Guowei Yang <471184555@qq.com>
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "mem/allocator.h"
#include "core/var.h"
#include "cudnn_conv_backward_w_op.h"
#include "cudnn_descriptor.h"
#include "cudnn_wrapper.h"
#include "cudnn_user_checks.h"
#include "cudnn_conv_plan.h"
#include "cudnn_conv_algo_key.h"
#include "core/executor.h"
#include "ops/op_register.h"
#include "mem/mem_info.h"

using namespace std;

namespace jittor {

static inline int findc(const string& format, const char& c) {
    if (c==format[0]) return 0;
    if (c==format[1]) return 1;
    if (c==format[2]) return 2;
    USER_CHECKop(c,==,format[3]) << "Not a valid format" << format << c;
    return 3;
}

#ifndef JIT
static inline void get_shape(Var* x, const char* f, const string& format, int& a, int& b, int &c, int& d) {
    auto& shape = x->shape;
    a = shape[findc(format, f[0])];
    b = shape[findc(format, f[1])];
    c = shape[findc(format, f[2])];
    d = shape[findc(format, f[3])];
}

static inline void set_shape(Var* x, const char* f, const string& format, int a, int b, int c, int d) {
    int64 shape[4];
    shape[findc(format, f[0])] = a;
    shape[findc(format, f[1])] = b;
    shape[findc(format, f[2])] = c;
    shape[findc(format, f[3])] = d;
    x->set_shape(NanoVector(
        shape[0], shape[1], shape[2], shape[3]));
}

static auto make_backwardw = op_constructor<VarPtr, Var*, Var*, int, int, int, int, int, int, int, int, int, string, string, string>("cudnn_conv_backward_w");

CudnnConvBackwardWOp::CudnnConvBackwardWOp(Var* x, Var* dy, int kh, int kw, int strideh, int stridew, int paddingh, int paddingw, int dilationh, int dilationw, int groups, string xformat, string wformat, string yformat)
        : x(x), dy(dy), kh(kh), kw(kw), strideh(strideh), stridew(stridew), paddingh(paddingh), paddingw(paddingw), dilationh(dilationh), dilationw(dilationw), groups(groups),
      xformat(move(xformat)), wformat(move(wformat)), yformat(move(yformat)) {
    cudnn_check_conv_inputs(x, dy, groups);
    cudnn_check_conv_axis(strideh, paddingh, dilationh, "height");
    cudnn_check_conv_axis(stridew, paddingw, dilationw, "width");
    cudnn_check_conv_layout(this->xformat, "abcd", "input");
    cudnn_check_conv_layout(this->wformat, "oihw", "weight");
    cudnn_check_conv_layout(this->yformat, "abcd", "output");
    USER_CHECK(kh > 0 && kw > 0) << "cuDNN convolution kernel dimensions must be positive";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    x->set_flag(VarFlags::_needed_by_backward);
    dy->set_flag(VarFlags::_needed_by_backward);
    // cuDNN needs one dtype for input, output gradient and weight gradient;
    // dtype_infer may pick a narrower one under amp_prefer16. See
    // cast_operand_to_compute_dtype.
    auto wtype = dtype_infer(dy->ns, x->ns);
    auto xt = cast_operand_to_compute_dtype(x, wtype);
    auto dyt = cast_operand_to_compute_dtype(dy, wtype);
    if (xt || dyt) {
        auto dwp = make_backwardw(xt ? xt.ptr : x, dyt ? dyt.ptr : dy,
            kh, kw, strideh, stridew, paddingh, paddingw, dilationh, dilationw,
            groups, this->xformat, this->wformat, this->yformat);
        forward(dwp);
        return;
    }
    dw = create_output(nullptr, wtype);
}

void CudnnConvBackwardWOp::infer_shape() {
    USER_CHECKop(x->shape.size(),==,4);
    USER_CHECKop(dy->shape.size(),==,4);
    int xn, xc, xh, xw, wh, ww, wci, wco, yn, yc, yh, yw;
    get_shape(x, "abcd", xformat, xn, xc, xh, xw);
    get_shape(dy, "abcd", yformat, yn, yc, yh, yw);
    wco = yc, wci = xc / groups;
    wh = kh;
    ww = kw;
    set_shape(dw, "oihw", wformat, wco, wci, wh, ww);
}

void CudnnConvBackwardWOp::jit_prepare(JK& jk) {
    jk << "«Tx:" << x->dtype();
    jk << "«Ty:" << dy->dtype();
    jk << "«Tw:" << dw->dtype();
    jk << "«XFORMAT:" << xformat;
    jk << "«WFORMAT:" << wformat;
    jk << "«YFORMAT:" << yformat;
}

static auto make_conv = op_constructor<VarPtr, Var*, Var*, int, int, int, int, int, int, int, string, string, string>("cudnn_conv");
static auto make_backwardx = op_constructor<VarPtr, Var*, Var*, int, int, int, int, int, int, int, int, int, string, string, string>("cudnn_conv_backward_x");

VarPtr CudnnConvBackwardWOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    int xn, xc, xh, xw;
    // Spatial sizes through the layout string, as infer_shape reads them.
    get_shape(x, "abcd", xformat, xn, xc, xh, xw);

    if (v_index == 0) {
        return make_backwardx(dout, dy, xh, xw, strideh, stridew, paddingh, paddingw, dilationh, dilationw, groups, xformat, wformat, yformat);
    } else {
        return make_conv(x, dout, strideh, stridew, paddingh, paddingw, dilationh, dilationw, groups, xformat, wformat, yformat);
    }
}


#else // JIT
#ifdef JIT_cuda

#pragma clang diagnostic ignored "-Wtautological-compare"

DECLARE_FLAG(int, keep_graph);
EXTERN_LIB int cudnn_benchmark;


void CudnnConvBackwardWOp::jit_run() {
    auto w = dw;
    auto y = dy;        
    cudnnHandle_t handle_ = cudnn_bind_stream();
    auto& bwdw_algo_cache = cudnn_bwdw_algo_cache();

    // Integer arithmetic on Var shapes down to the backend fast path; the
    // legacy descriptors are built below, only if the fallback needs them.
    int dimX[] = {
        (int)x->shape[findc("@XFORMAT", 'a')], // n
        (int)x->shape[findc("@XFORMAT", 'b')], // c
        (int)x->shape[findc("@XFORMAT", 'c')], // h
        (int)x->shape[findc("@XFORMAT", 'd')], // w
    };
    int _strideX[] = {0,0,0,1};
    for (int i=2; i>=0; i--) _strideX[i] = _strideX[i+1] * x->shape[i+1];
    int strideX[] = {
        _strideX[findc("@XFORMAT", 'a')], // n
        _strideX[findc("@XFORMAT", 'b')], // c
        _strideX[findc("@XFORMAT", 'c')], // h
        _strideX[findc("@XFORMAT", 'd')], // w
    };
    auto ws = w->shape;
    // cuDNN takes filter dimensions in KCRS order whatever the memory layout;
    // read them through the layout string, as infer_shape does.
    int dimW[] = {
        (int)ws[findc("@WFORMAT", 'o')], (int)ws[findc("@WFORMAT", 'i')],
        (int)ws[findc("@WFORMAT", 'h')], (int)ws[findc("@WFORMAT", 'w')],
    };
    // cudnn only support this two format
    // https://docs.nvidia.com/deeplearning/sdk/cudnn-api/index.html#cudnnSetFilterNdDescriptor
    #define filterFormat_oihw CUDNN_TENSOR_NCHW
    #define filterFormat_ohwi CUDNN_TENSOR_NHWC

    int padA[] = {paddingh, paddingw};
    int convstrideA[] = {strideh, stridew};
    int dilationA[] = {dilationh, dilationw};
    // difference between
    // CUDNN_CONVOLUTION and CUDNN_CROSS_CORRELATION
    // is the kernel rc order
    // currently, No perf difference is observed between
    // this two mode
    bool has_fp16_or_bf16 = x->dtype() == ns_float16
        || y->dtype() == ns_float16 || w->dtype() == ns_float16
        || x->dtype() == ns_bfloat16
        || y->dtype() == ns_bfloat16 || w->dtype() == ns_bfloat16;
    cudnnDataType_t conv_compute_type =
        cudnn_conv_compute_type(has_fp16_or_bf16, getDataType<Ty>());
    int conv_math_key = 0;
#ifndef IS_ROCM
    bool fp32_conv = x->dtype() == ns_float32
        && y->dtype() == ns_float32 && w->dtype() == ns_float32;
    cudnnMathType_t conv_math_type =
        cudnn_conv_math_type(has_fp16_or_bf16, fp32_conv);
    conv_math_key = static_cast<int>(conv_math_type);
#endif
    LOGvvv << "cudnn_conv_backward_w precision select:"
        << "precision=" >> float32_precision_tier_name(float32_cudnn_tier())
        << "computeType=" >> cudnn_data_type_name(conv_compute_type)
        << "mathType=" >> cudnn_math_type_name(conv_math_key);

    int dimY[] = {
        (int)y->shape[findc("@YFORMAT", 'a')], // n
        (int)y->shape[findc("@YFORMAT", 'b')], // c
        (int)y->shape[findc("@YFORMAT", 'c')], // h
        (int)y->shape[findc("@YFORMAT", 'd')], // w
    };
    int _strideY[] = {0,0,0,1};
    for (int i=2; i>=0; i--) _strideY[i] = _strideY[i+1] * y->shape[i+1];
    int strideY[] = {
        _strideY[findc("@YFORMAT", 'a')], // n
        _strideY[findc("@YFORMAT", 'b')], // c
        _strideY[findc("@YFORMAT", 'c')], // h
        _strideY[findc("@YFORMAT", 'd')], // w
    };

#ifndef IS_ROCM
    const ConvPlanRequest req = [&]() {
        const int saved_benchmark = cudnn_benchmark;
        if (keep_graph == 2 && cudnn_benchmark == 0) cudnn_benchmark = 1;
        ConvPlanRequest built = conv_plan_request(
            CONV_PLAN_BWD_FILTER,
            getDataType<Tx>(), getDataType<Tw>(), getDataType<Ty>(),
            dimX, strideX, dimW,
            filterFormat_@WFORMAT == CUDNN_TENSOR_NHWC,
            dimY, strideY, padA, convstrideA, dilationA, conv_math_type);
        cudnn_benchmark = saved_benchmark;
        return built;
    }();
    // cuDNN's backend heuristics for strict-FP32 3x3 NCHW filter gradients can
    // omit legacy Winograd Nonfused even when it is 20-25% faster. Without
    // benchmarking, take Winograd directly; with benchmarking, time Winograd
    // against the best backend plan once and cache the winner.
    const bool winograd_eligible = !req.deterministic && fp32_conv && !req.allow_tf32
        && groups == 1 && filterFormat_@WFORMAT == CUDNN_TENSOR_NCHW
        && strideX[3] == 1 && strideY[3] == 1
        && strideX[2] == dimX[3] && strideY[2] == dimY[3]
        && strideX[1] == (int64)dimX[2] * dimX[3]
        && strideY[1] == (int64)dimY[2] * dimY[3]
        && dimW[2] == 3 && dimW[3] == 3
        && strideh == 1 && stridew == 1 && dilationh == 1 && dilationw == 1
        && dimX[1] >= 64 && dimY[1] >= 64
        && dimX[2] >= 8 && dimX[3] >= 8 && dimY[2] >= 8 && dimY[3] >= 8;
    const bool prefer_winograd = !req.benchmark && winograd_eligible;
    ConvPlanEntry* bench_entry = nullptr;
    if (!winograd_eligible) {
        if (cudnn_conv_backend_run(req, x->ptr<Tx>(), w->ptr<Tw>(), y->ptr<Ty>()))
            return;
    } else if (req.benchmark) {
        bench_entry = cudnn_conv_backend_entry(req, x->ptr<Tx>(), w->ptr<Tw>(), y->ptr<Ty>());
        if (bench_entry && bench_entry->prefer_legacy_winograd == 0) {
            cudnn_conv_backend_execute_entry(*bench_entry, req.kind, x->ptr<Tx>(), w->ptr<Tw>(), y->ptr<Ty>());
            return;
        }
    }
#endif

    // ---- legacy cuDNN API fallback: from here on descriptors are needed ----
    CudnnTensorDescriptor cudnnIdesc;
    CudnnFilterDescriptor cudnnFdesc;
    CudnnTensorDescriptor cudnnOdesc;
    CudnnConvolutionDescriptor cudnnConvDesc;

    checkCudaErrors(cudnnSetTensorNdDescriptor(
        cudnnIdesc, getDataType<Tx>(), 4, dimX, strideX));
    checkCudaErrors(cudnnSetFilterNdDescriptor(
        cudnnFdesc, getDataType<Tw>(), filterFormat_@WFORMAT, 4, dimW));
    checkCudaErrors(cudnnSetTensorNdDescriptor(
        cudnnOdesc, getDataType<Ty>(), 4, dimY, strideY));
    checkCudaErrors(cudnnSetConvolutionNdDescriptor(
        cudnnConvDesc, /*convDim=*/2, padA, convstrideA, dilationA,
        CUDNN_CROSS_CORRELATION, conv_compute_type));
    // MIOpen requires groups to be set after descriptor initialization
    checkCudaErrors(cudnnSetConvolutionGroupCount( cudnnConvDesc, groups ));
#ifndef IS_ROCM
    checkCudaErrors(cudnnSetConvolutionMathType(cudnnConvDesc, conv_math_type));
#endif
    const auto run = [&](cudnnConvolutionBwdFilterAlgo_t algorithm, size_t bytes) {
        CudnnWorkspace workspace(bytes);
        CudnnScalingType<Ty> alpha = 1, beta = 0;
        return cudnnConvolutionBackwardFilter(
            handle_, &alpha, cudnnIdesc, x->ptr<Tx>(), cudnnOdesc, y->ptr<Ty>(),
            cudnnConvDesc, algorithm, workspace.ptr, workspace.size,
            &beta, cudnnFdesc, w->ptr<Tw>());
    };
#ifndef IS_ROCM
    if (prefer_winograd || (winograd_eligible && req.benchmark)) {
        constexpr auto winograd = CUDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED;
        size_t bytes = 0;
        auto status = cudnnGetConvolutionBackwardFilterWorkspaceSize(
            handle_, cudnnIdesc, cudnnOdesc, cudnnConvDesc, cudnnFdesc, winograd, &bytes);
        const bool wino_fits = (status == CUDNN_STATUS_SUCCESS
            && bytes <= mem_info.total_cuda_ram * max_workspace_ratio);
        if (prefer_winograd || (bench_entry && bench_entry->prefer_legacy_winograd == 1)) {
            if (wino_fits) {
                status = run(winograd, bytes);
                if (status == CUDNN_STATUS_SUCCESS) return;
            }
            if (status != CUDNN_STATUS_SUCCESS && status != CUDNN_STATUS_NOT_SUPPORTED
                    && status != CUDNN_STATUS_ARCH_MISMATCH)
                checkCudaErrors(status);
            if (bench_entry) {
                bench_entry->prefer_legacy_winograd = 0;
                cudnn_conv_backend_execute_entry(*bench_entry, req.kind, x->ptr<Tx>(), w->ptr<Tw>(), y->ptr<Ty>());
                return;
            }
            if (cudnn_conv_backend_run(req, x->ptr<Tx>(), w->ptr<Tw>(), y->ptr<Ty>())) return;
        } else if (bench_entry && bench_entry->prefer_legacy_winograd == -1) {
            cudaStream_t stream = cuda_compute_stream(current_device());
            cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess) {
                cudaGetLastError();
                capture = cudaStreamCaptureStatusNone;
            }
            if (wino_fits && capture == cudaStreamCaptureStatusNone && bench_entry->best_ms < 1e30f) {
                float wino_ms = 1e30f;
                CudnnWorkspace ws(bytes);
                CudnnScalingType<Ty> alpha = 1, beta = 0;
                auto exec_wino = [&]() {
                    return cudnnConvolutionBackwardFilter(
                        handle_, &alpha, cudnnIdesc, x->ptr<Tx>(), cudnnOdesc, y->ptr<Ty>(),
                        cudnnConvDesc, winograd, ws.ptr, ws.size,
                        &beta, cudnnFdesc, w->ptr<Tw>()) == CUDNN_STATUS_SUCCESS;
                };
                if (exec_wino()) {
                    cudaEvent_t ev_start, ev_stop;
                    cudaEventCreate(&ev_start); cudaEventCreate(&ev_stop);
                    cudaEventRecord(ev_start, stream);
                    bool ok = exec_wino() && exec_wino() && exec_wino() && exec_wino();
                    cudaEventRecord(ev_stop, stream); cudaEventSynchronize(ev_stop);
                    if (ok) cudaEventElapsedTime(&wino_ms, ev_start, ev_stop);
                    cudaEventDestroy(ev_start); cudaEventDestroy(ev_stop);
                }
                if (wino_ms < bench_entry->best_ms) {
                    bench_entry->prefer_legacy_winograd = 1;
                    return;
                }
            }
            bench_entry->prefer_legacy_winograd = 0;
            cudnn_conv_backend_execute_entry(*bench_entry, req.kind, x->ptr<Tx>(), w->ptr<Tw>(), y->ptr<Ty>());
            return;
        }
    }
#endif
    cudnnConvolutionBwdFilterAlgo_t algos[] = {
        CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0,
        CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1,
        CUDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT,
        CUDNN_CONVOLUTION_BWD_FILTER_ALGO_3,
        CUDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED,
        CUDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT_TILING,
    };
    int num_algos = CUDNN_CONVOLUTION_BWD_FILTER_ALGO_COUNT;
    int perf_count;
    STACK_ALLOC(cudnnConvolutionBwdFilterAlgoPerf_t,perf_results,num_algos);
    cudnnConvolutionBwdFilterAlgo_t algo;
#ifndef IS_ROCM
    const bool deterministic = backend_deterministic_algorithms_enabled();
#else
    const bool deterministic = false;
#endif
    bool benchmark = !deterministic;

    // The key is a POD struct hashed as its bytes; see cudnn_conv_algo_key.h,
    // and tests/backends/cuda/test_cudnn_conv_algo_key.py for what keeps two
    // configurations that need different algorithms from sharing an entry.
    //
    // The text this replaced was written into the shared jit key buffer, which
    // the executor had already filled with the key of the kernel running right
    // now. It also carried strictly less than the configuration it stood for:
    // no operand dtypes, no strides, no output extent and no workspace budget.
    // So an fp16 convolution took the algorithm measured for the fp32 one of
    // the same shape, and an NHWC one took the NCHW one's -- `dimX` is read
    // through the layout string and is identical for both, only the strides
    // differ. And `paddingh` and `paddingw` were concatenated with nothing
    // between them into variable-length hex, so padding (1,17) and (17,1) both
    // wrote "111".
    ConvAlgoKey algo_key = conv_algo_key(
        CONV_ALGO_BWD_FILTER, 2,
        getDataType<Tx>(), getDataType<Tw>(), getDataType<Ty>(),
        conv_compute_type, conv_math_key,
        filterFormat_@WFORMAT, groups, max_workspace_ratio,
        dimX, strideX, dimW, dimY, strideY,
        padA, convstrideA, dilationA, deterministic ? 1 : 0);
    auto iter = bwdw_algo_cache.find(algo_key);
    
    if (iter!=bwdw_algo_cache.end()) algo = iter->second;
    else {
        if (bwdw_algo_cache.size()>=max_cache_size) benchmark = false;
        if (benchmark) {
            size_t max_ws_size = 0;
            for (int i = 0; i < num_algos; i++) {
                size_t sz;
                cudnnStatus_t ret = cudnnGetConvolutionBackwardFilterWorkspaceSize(handle_, cudnnIdesc, cudnnOdesc, cudnnConvDesc, cudnnFdesc, algos[i], &sz);
                // continue if use too much workspace
                if (sz > mem_info.total_cuda_ram * max_workspace_ratio) continue;
                if (CUDNN_STATUS_SUCCESS == ret && sz > max_ws_size) max_ws_size = sz;
            } 
            CudnnWorkspace search_ws(max_ws_size);
            checkCudaErrors(cudnnFindConvolutionBackwardFilterAlgorithmEx(
                handle_,
                cudnnIdesc, x->ptr<Tx>(),
                cudnnOdesc, y->ptr<Ty>(),
                cudnnConvDesc,
                cudnnFdesc, w->ptr<Tw>(),
                num_algos,
                &perf_count,
                perf_results,
                search_ws.ptr,
                search_ws.size));
        } else {
            checkCudaErrors(cudnnGetConvolutionBackwardFilterAlgorithm_v7(
                handle_,
                cudnnIdesc,
                cudnnOdesc,
                cudnnConvDesc,
                cudnnFdesc,
                num_algos,
                &perf_count,
                perf_results));
        }
        int best_algo_idx=-1;
        for (int i = 0; i < perf_count; i++) 
            if (perf_results[i].status == CUDNN_STATUS_SUCCESS
#ifndef IS_ROCM
                && (!deterministic || perf_results[i].determinism == CUDNN_DETERMINISTIC)
#endif
            ){
                best_algo_idx=i;
                break;
            }
        ASSERT(best_algo_idx!=-1);
        algo=perf_results[best_algo_idx].algo;
        // Cache the choice whether it was measured or merely predicted.
        // cudnnGet*Algorithm_v7 is deterministic for a descriptor set, so its
        // answer is as reusable as a benchmarked one -- and it is a cuDNN call
        // per convolution, not a free lookup. Caching only the benchmarked
        // answer left the default path re-querying on every invocation: a
        // diffusers UNet step made 663 of these queries where 27 would do, and
        // that query, not the algorithm it returned, was the cost.
        if (bwdw_algo_cache.size() < (size_t)max_cache_size) {
            bwdw_algo_cache[algo_key] = algo;
            if (bwdw_algo_cache.size()==(size_t)max_cache_size)
                LOGw << "backward w algorithm cache is full";
        }
    }

    // TODO: warp work space
    size_t workSpaceSize;
    checkCudaErrors (cudnnGetConvolutionBackwardFilterWorkspaceSize(
        handle_, cudnnIdesc, cudnnOdesc, cudnnConvDesc, 
        cudnnFdesc, algo, &workSpaceSize));
    checkCudaErrors(run(algo, workSpaceSize));
}
#endif
#endif // JIT

} // jittor
