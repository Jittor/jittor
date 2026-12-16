// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "core/var.h"
#include "cudnn_conv3d_op.h"
#include "cudnn_descriptor.h"
#include "cudnn_wrapper.h"
#include "cudnn_user_checks.h"
#include "cudnn_conv_algo_key.h"
#include "cudnn_conv_plan.h"
#include "core/executor.h"
#include "ops/op_register.h"
#include "mem/mem_info.h"

using namespace std;

namespace jittor {

#pragma GCC diagnostic ignored "-Wunused-variable"

#ifndef JIT

static auto make_conv3d = op_constructor<VarPtr, Var*, Var*, int, int, int, int, int, int, int, int, int, int, string>("cudnn_conv3d");

CudnnConv3dOp::CudnnConv3dOp(Var* x, Var* w, int strided, int strideh, int stridew, int paddingd, int paddingh, int paddingw, int dilationd, int dilationh, int dilationw, int groups, string xformat)
    : x(x), w(w), strided(strided), strideh(strideh), stridew(stridew), paddingd(paddingd), paddingh(paddingh), paddingw(paddingw), dilationd(dilationd), dilationh(dilationh), dilationw(dilationw), groups(groups),
      xformat(move(xformat)) {
    cudnn_check_conv_inputs(x, w, groups);
    cudnn_check_conv_axis(strideh, paddingh, dilationh, "height");
    cudnn_check_conv_axis(stridew, paddingw, dilationw, "width");
    cudnn_check_conv_axis(strided, paddingd, dilationd, "depth");
    USER_CHECK(this->xformat == "ncdhw" || this->xformat == "ndhwc") << "Not a valid format for cuDNN conv3d" << this->xformat;
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    x->set_flag(VarFlags::_needed_by_backward);
    w->set_flag(VarFlags::_needed_by_backward);
    // cuDNN needs one dtype for input, filter and output. dtype_infer can pick
    // a narrower one (amp_prefer16 over float32 operands); hand it operands of
    // that dtype rather than a request no algorithm satisfies.
    auto ytype = dtype_infer(x->ns, w->ns);
    auto xt = cast_operand_to_compute_dtype(x, ytype);
    auto wt = cast_operand_to_compute_dtype(w, ytype);
    if (xt || wt) {
        auto yp = make_conv3d(xt ? xt.ptr : x, wt ? wt.ptr : w,
            strided, strideh, stridew, paddingd, paddingh, paddingw,
            dilationd, dilationh, dilationw, groups, this->xformat);
        forward(yp);
        return;
    }
    y = create_output(nullptr, ytype);
}

void CudnnConv3dOp::infer_shape() {
    USER_CHECKop(x->shape.size(),==,5);
    USER_CHECKop(w->shape.size(),==,5);
    int xn, xc, xd, xh, xw, wd, wh, ww, wci, wco, yn, yc, yd, yh, yw;
    if (xformat == "ncdhw")
        x->shape.unpack(xn, xc, xd, xh, xw);
    else
        x->shape.unpack(xn, xd, xh, xw, xc);
    w->shape.unpack(wco, wci, wd, wh, ww);
    USER_CHECKop(wci * groups,==,xc);
    yn = xn, yc = wco;
    yd = (xd+paddingd*2-wd*dilationd+dilationd-1)/strided+1;
    yh = (xh+paddingh*2-wh*dilationh+dilationh-1)/strideh+1;
    yw = (xw+paddingw*2-ww*dilationw+dilationw-1)/stridew+1;
    if (xformat == "ncdhw")
        y->set_shape(NanoVector(yn, yc, yd, yh, yw));
    else
        y->set_shape(NanoVector(yn, yd, yh, yw, yc));
}

void CudnnConv3dOp::jit_prepare(JK& jk) {
    jk << "«Tx:" << x->dtype();
    jk << "«Ty:" << y->dtype();
    jk << "«Tw:" << w->dtype();
}

static auto make_backwardx = op_constructor<VarPtr, Var*, Var*, int, int, int, int, int, int, int, int, int, int, int, int, int, string>("cudnn_conv3d_backward_x");
static auto make_backwardw = op_constructor<VarPtr, Var*, Var*, int, int, int, int, int, int, int, int, int, int, int, int, int, string>("cudnn_conv3d_backward_w");

VarPtr CudnnConv3dOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    int xn, xc, xd, xh, xw, wd, wh, ww, wci, wco, yn, yc, yd, yh, yw;
    if (xformat == "ncdhw")
        x->shape.unpack(xn, xc, xd, xh, xw);
    else
        x->shape.unpack(xn, xd, xh, xw, xc);
    w->shape.unpack(wco, wci, wd, wh, ww);
    if (v_index == 0) {
        return make_backwardx(w, dout, xd, xh, xw, strided, strideh, stridew, paddingd, paddingh, paddingw, dilationd, dilationh, dilationw, groups, xformat);
    } else {
        return make_backwardw(x, dout, wd, wh, ww, strided, strideh, stridew, paddingd, paddingh, paddingw, dilationd, dilationh, dilationw, groups, xformat);
    }
}

// unordered_map<string, cudnnConvolutionFwdAlgo_t> fwd_algo_cache;

#else // JIT
#ifdef JIT_cuda

#pragma clang diagnostic ignored "-Wtautological-compare"

DECLARE_FLAG(int, keep_graph);
EXTERN_LIB int cudnn_benchmark;

template <typename T_ELEM> __inline__  cudnnDataType_t getDataType();
// template <> __inline__ cudnnDataType_t getDataType<half1>() { return CUDNN_DATA_HALF;   }
// template <> __inline__ cudnnDataType_t getDataType<float>() { return CUDNN_DATA_FLOAT;  }

void CudnnConv3dOp::jit_run() {
    cudnnHandle_t handle_ = cudnn_bind_stream();
    auto& fwd_algo_cache = cudnn_fwd_algo_cache();

    int xn, xc, xd, xh, xw, wd, wh, ww, wci, wco, yn, yc, yd, yh, yw;
    int sx[] = {0,0,0,0,1};
    for (int i=3; i>=0; i--) sx[i] = sx[i+1] * x->shape[i+1];
    int strideX[5];
    if (xformat == "ncdhw") {
        x->shape.unpack(xn, xc, xd, xh, xw);
        int tmp[5] = {sx[0],sx[1],sx[2],sx[3],sx[4]};
        memcpy(strideX, tmp, sizeof(tmp));
    } else {
        x->shape.unpack(xn, xd, xh, xw, xc);
        int tmp[5] = {sx[0],sx[4],sx[1],sx[2],sx[3]};
        memcpy(strideX, tmp, sizeof(tmp));
    }
    int dimX[] = {xn, xc, xd, xh, xw};

    auto ws = w->shape;
    int dimW[] = {(int)ws[0],(int)ws[1],(int)ws[2],(int)ws[3],(int)ws[4]};
    #define filterFormat_oihw CUDNN_TENSOR_NCHW
    #define filterFormat_ohwi CUDNN_TENSOR_NHWC

    int padA[] = {paddingd, paddingh, paddingw};
    int convstrideA[] = {strided, strideh, stridew};
    int dilationA[] = {dilationd, dilationh, dilationw};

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
    LOGvvv << "cudnn_conv3d precision select:"
        << "precision=" >> float32_precision_tier_name(float32_cudnn_tier())
        << "computeType=" >> cudnn_data_type_name(conv_compute_type)
        << "mathType=" >> cudnn_math_type_name(conv_math_key);

    int sy[] = {0,0,0,0,1};
    for (int i=3; i>=0; i--) sy[i] = sy[i+1] * y->shape[i+1];
    int strideY[5];
    if (xformat == "ncdhw") {
        y->shape.unpack(yn, yc, yd, yh, yw);
        int tmp[5] = {sy[0],sy[1],sy[2],sy[3],sy[4]};
        memcpy(strideY, tmp, sizeof(tmp));
    } else {
        y->shape.unpack(yn, yd, yh, yw, yc);
        int tmp[5] = {sy[0],sy[4],sy[1],sy[2],sy[3]};
        memcpy(strideY, tmp, sizeof(tmp));
    }
    int dimY[] = {yn, yc, yd, yh, yw};

#ifndef IS_ROCM
    {
        // Backend-API plan cache; falls through to the legacy path below when
        // no plan can be built for this configuration.
        const ConvPlanRequest req = [&]() {
            const int saved_benchmark = cudnn_benchmark;
            if (keep_graph == 2 && cudnn_benchmark == 0) cudnn_benchmark = 1;
            ConvPlanRequest built = conv_plan_request_3d(
                CONV_PLAN_FWD,
                getDataType<Tx>(), getDataType<Tw>(), getDataType<Ty>(),
                dimX, strideX, dimW, false,
                dimY, strideY, padA, convstrideA, dilationA, conv_math_type);
            cudnn_benchmark = saved_benchmark;
            return built;
        }();
        LOGvvv << "cudnn_conv3d fwd algo cache key:"
            << "conv3d.fwd;x=" >> x->dtype().to_cstring()
            >> ";w=" >> w->dtype().to_cstring()
            >> ";y=" >> y->dtype().to_cstring()
            >> ";workspace_ratio=" >> max_workspace_ratio
            >> ";hash=" >> ConvPlanRequestHash()(req);
        if (cudnn_conv_backend_run(req, x->ptr<Tx>(), w->ptr<Tw>(), y->ptr<Ty>())) {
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
        cudnnIdesc, getDataType<Tx>(), 5, dimX, strideX));
    checkCudaErrors(cudnnSetFilterNdDescriptor(
        cudnnFdesc, getDataType<Tw>(), filterFormat_oihw, 5, dimW));
    checkCudaErrors(cudnnSetTensorNdDescriptor(
        cudnnOdesc, getDataType<Ty>(), 5, dimY, strideY));
    checkCudaErrors(cudnnSetConvolutionNdDescriptor(
        cudnnConvDesc, 3, padA, convstrideA, dilationA,
        CUDNN_CROSS_CORRELATION, conv_compute_type));
    // MIOpen requires groups to be set after descriptor initialization
    checkCudaErrors(cudnnSetConvolutionGroupCount(cudnnConvDesc, groups));
#ifndef IS_ROCM
    checkCudaErrors(cudnnSetConvolutionMathType(cudnnConvDesc, conv_math_type));
#endif

    cudnnConvolutionFwdAlgo_t algos[] = {
         CUDNN_CONVOLUTION_FWD_ALGO_GEMM,
         CUDNN_CONVOLUTION_FWD_ALGO_FFT,
         CUDNN_CONVOLUTION_FWD_ALGO_FFT_TILING,
         CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM,
         CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM,
         CUDNN_CONVOLUTION_FWD_ALGO_DIRECT,
         CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD,
         CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED,
    };
    int num_algos = CUDNN_CONVOLUTION_FWD_ALGO_COUNT;
    int perf_count;
    STACK_ALLOC(cudnnConvolutionFwdAlgoPerf_t,perf_results,num_algos);
    cudnnConvolutionFwdAlgo_t algo;
    // Same criterion as conv2d: cudnn_benchmark alone decides.
    // Half precision used to be excluded here, which meant a 3D half
    // convolution was never measured and the flag did nothing in 3D
    // backward at all.
#ifndef IS_ROCM
    const bool deterministic = backend_deterministic_algorithms_enabled();
#else
    const bool deterministic = false;
#endif
    bool benchmark = !deterministic && cudnn_benchmark != 0;

    // The key is a POD struct hashed as its bytes; see cudnn_conv_algo_key.h,
    // and tests/backends/cuda/test_cudnn_conv_algo_key.py for what keeps two
    // configurations that need different algorithms from sharing an entry.
    //
    // conv3d shares this table with conv2d, which `spatial_dims` is what
    // separates -- the text this replaced spelled that as a "conv3d.fwd;"
    // prefix. The text also ran the three padding values together with nothing
    // between them into variable-length hex, so (1,1,17), (1,17,1) and (17,1,1)
    // all wrote "1111"; and it carried no strides, so a channels-last
    // convolution took the algorithm measured for the contiguous one.
    ConvAlgoKey algo_key = conv_algo_key(
        CONV_ALGO_FWD, 3,
        getDataType<Tx>(), getDataType<Tw>(), getDataType<Ty>(),
        conv_compute_type, conv_math_key,
        filterFormat_oihw, groups, max_workspace_ratio,
        dimX, strideX, dimW, dimY, strideY,
        padA, convstrideA, dilationA, deterministic ? 1 : 0);
    // A description of that key, for debugging. LOGvvv does not evaluate its
    // operands unless the level asks for them, so this is free when off.
    // The hash is in the line because
    // tests/backends/cuda/test_cudnn_conv3d_algo_cache.py reads these lines to
    // check that an fp32 and an fp16 convolution of the same shape do not
    // share an entry; without it that check would be measuring this text
    // rather than the key the table is actually consulted with.
    LOGvvv << "cudnn_conv3d fwd algo cache key:"
        << "conv3d.fwd;x=" >> x->dtype().to_cstring()
        >> ";w=" >> w->dtype().to_cstring()
        >> ";y=" >> y->dtype().to_cstring()
        >> ";workspace_ratio=" >> max_workspace_ratio
        >> ";hash=" >> ConvAlgoKeyHash()(algo_key);
    auto iter = fwd_algo_cache.find(algo_key);
    
    if (iter!=fwd_algo_cache.end()) algo = iter->second;
    else {
        bool cache_algo = fwd_algo_cache.size() < max_cache_size;
        if (!cache_algo) benchmark = false;
        if (benchmark) {
            size_t max_ws_size = 0;
            for (int i = 0; i < num_algos; i++) {
                size_t sz;
                cudnnStatus_t ret = cudnnGetConvolutionForwardWorkspaceSize(
                    handle_, cudnnIdesc, cudnnFdesc, cudnnConvDesc, 
                    cudnnOdesc, algos[i], &sz);
                // continue if use too much workspace
                if (sz > mem_info.total_cuda_ram * max_workspace_ratio) continue;
                if (CUDNN_STATUS_SUCCESS == ret && sz > max_ws_size) max_ws_size = sz;
            } 
            CudnnWorkspace search_ws(max_ws_size);
            checkCudaErrors(cudnnFindConvolutionForwardAlgorithmEx(
                handle_,
                cudnnIdesc, x->ptr<Tx>(),
                cudnnFdesc, w->ptr<Tw>(),
                cudnnConvDesc,
                cudnnOdesc, y->ptr<Ty>(),
                num_algos,
                &perf_count,
                perf_results,
                search_ws.ptr,
                search_ws.size));
        } else {
            checkCudaErrors(cudnnGetConvolutionForwardAlgorithm_v7(
                handle_,
                cudnnIdesc,
                cudnnFdesc,
                cudnnConvDesc,
                cudnnOdesc,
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
#ifndef IS_ROCM
        if (best_algo_idx == -1 && xformat != "ncdhw") {
            int ncdhwStrideX[5] = {xc*xd*xh*xw, xd*xh*xw, xh*xw, xw, 1};
            int ncdhwStrideY[5] = {yc*yd*yh*yw, yd*yh*yw, yh*yw, yw, 1};
            CudnnTensorDescriptor cudnnIdescNc, cudnnOdescNc;
            checkCudaErrors(cudnnSetTensorNdDescriptor(
                cudnnIdescNc, getDataType<Tx>(), 5, dimX, ncdhwStrideX));
            checkCudaErrors(cudnnSetTensorNdDescriptor(
                cudnnOdescNc, getDataType<Ty>(), 5, dimY, ncdhwStrideY));
            checkCudaErrors(cudnnGetConvolutionForwardAlgorithm_v7(
                handle_, cudnnIdescNc, cudnnFdesc, cudnnConvDesc, cudnnOdescNc,
                num_algos, &perf_count, perf_results));
            for (int i = 0; i < perf_count; i++) {
                if (perf_results[i].status == CUDNN_STATUS_SUCCESS
                    && (!deterministic || perf_results[i].determinism == CUDNN_DETERMINISTIC)) {
                    best_algo_idx = i;
                    break;
                }
            }
            if (best_algo_idx != -1) {
                cudnnConvolutionFwdAlgo_t nc_algo = perf_results[best_algo_idx].algo;
                size_t nc_ws_size = 0;
                checkCudaErrors(cudnnGetConvolutionForwardWorkspaceSize(
                    handle_, cudnnIdescNc, cudnnFdesc, cudnnConvDesc, cudnnOdescNc,
                    nc_algo, &nc_ws_size));
                CudnnWorkspace x_nc((size_t)x->num * sizeof(Tx));
                CudnnWorkspace y_nc((size_t)y->num * sizeof(Ty));
                CudnnWorkspace workSpaceNc(nc_ws_size);
                CudnnScalingType<Tx> alpha_x = 1, beta_x = 0;
                CudnnScalingType<Ty> alpha_y = 1, beta_y = 0;
                checkCudaErrors(cudnnTransformTensor(
                    handle_, (void*)(&alpha_x), cudnnIdesc, x->ptr<Tx>(),
                    (void*)(&beta_x), cudnnIdescNc, x_nc.ptr));
                checkCudaErrors(cudnnConvolutionForward(
                    handle_, (void*)(&alpha_y),
                    cudnnIdescNc, x_nc.ptr,
                    cudnnFdesc, w->ptr<Tw>(),
                    cudnnConvDesc, nc_algo,
                    workSpaceNc.ptr, workSpaceNc.size,
                    (void*)(&beta_y),
                    cudnnOdescNc, y_nc.ptr));
                checkCudaErrors(cudnnTransformTensor(
                    handle_, (void*)(&alpha_y), cudnnOdescNc, y_nc.ptr,
                    (void*)(&beta_y), cudnnOdesc, y->ptr<Ty>()));
                return;
            }
        }
#endif
        ASSERT(best_algo_idx!=-1);
        algo=perf_results[best_algo_idx].algo;
        if (cache_algo) {
            fwd_algo_cache[algo_key] = algo;
            if (fwd_algo_cache.size()==max_cache_size)
                LOGw << "forward_ algorithm cache is full";
        }
    }

    // TODO: warp work space
    size_t workSpaceSize;
    checkCudaErrors (cudnnGetConvolutionForwardWorkspaceSize(
        handle_, cudnnIdesc, cudnnFdesc, cudnnConvDesc, 
        cudnnOdesc, algo, &workSpaceSize) );
    CudnnWorkspace workSpace(workSpaceSize);
    CudnnScalingType<Ty> alpha=1, beta=0;
    checkCudaErrors(cudnnConvolutionForward(
        handle_,
        (void*)(&alpha),
        cudnnIdesc, x->ptr<Tx>(),
        cudnnFdesc, w->ptr<Tw>(),
        cudnnConvDesc,
        algo,
        workSpace.ptr, workSpace.size,
        (void*)(&beta),
        cudnnOdesc, y->ptr<Ty>())
    );
}
#endif
#endif // JIT

} // jittor
