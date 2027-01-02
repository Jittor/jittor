// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// Maintainers: Jittor core maintainers.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once

#if !defined(__CUDACC_RTC__)
#include <cstdint>
#if !defined(__CUDA_ARCH__) && !(defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__)
#include <cstdio>
#include <stdexcept>
#include <string>
#endif
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#define JT_TV_HD __host__ __device__ __forceinline__
#define JT_TV_CONSTEXPR_HD __host__ __device__ constexpr
#else
#define JT_TV_HD inline
#define JT_TV_CONSTEXPR_HD constexpr
#endif

namespace jittor {

#if defined(__CUDACC_RTC__)
using tensor_view_index_t = long long;
#else
using tensor_view_index_t = int64_t;
#endif

namespace detail {

template <bool B, typename T = void>
struct tv_enable_if {};

template <typename T>
struct tv_enable_if<true, T> {
    using type = T;
};

template <typename T>
struct tv_is_const {
    static constexpr bool value = false;
};

template <typename T>
struct tv_is_const<const T> {
    static constexpr bool value = true;
};

JT_TV_HD void jt_code_check_bounds_always(int axis, long long idx, long long bound) {
    if (idx < 0 || idx >= bound) {
#if defined(__CUDA_ARCH__) || (defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__)
        printf("[jt.code debug] index out of bounds on axis %d: %lld not in [0, %lld)\n",
               axis, idx, bound);
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
        __builtin_trap();
#else
        __trap();
#endif
#else
        throw std::out_of_range(
            "[jt.code debug] index out of bounds on axis " + std::to_string(axis)
            + ": " + std::to_string(idx) + " not in [0, " + std::to_string(bound) + ")");
#endif
    }
}

} // namespace detail

JT_TV_HD void jt_code_check_bounds(int axis, long long idx, long long bound) {
#ifdef JT_CODE_DEBUG
    detail::jt_code_check_bounds_always(axis, idx, bound);
#else
    (void)axis;
    (void)idx;
    (void)bound;
#endif
}

JT_TV_HD long long jt_code_checked_axis(int axis, long long idx, long long bound) {
    jt_code_check_bounds(axis, idx, bound);
    return idx;
}

template <typename T, int D, typename IndexT = tensor_view_index_t>
struct TensorView {
    static_assert(D > 0, "TensorView<T, D> requires D >= 0");

    using value_type = T;
    using index_type = IndexT;

    T* ptr = nullptr;
    IndexT shape[D] = {};
    IndexT stride[D] = {};

    JT_TV_CONSTEXPR_HD int rank() const noexcept { return D; }

    JT_TV_HD T* data() const noexcept { return ptr; }

    JT_TV_HD IndexT size(int d) const {
        jt_code_check_bounds(0, static_cast<long long>(d), static_cast<long long>(D));
        return shape[d];
    }

    JT_TV_HD IndexT stride_at(int d) const {
        jt_code_check_bounds(0, static_cast<long long>(d), static_cast<long long>(D));
        return stride[d];
    }

    JT_TV_HD IndexT numel() const noexcept {
        IndexT n = 1;
        for (int d = 0; d < D; ++d) {
            n *= shape[d];
        }
        return n;
    }

    template <typename... Idx>
    JT_TV_HD T& operator()(Idx... indices) const {
        static_assert(sizeof...(Idx) == D,
                      "TensorView::operator() rank mismatch: expected D indices");
        const IndexT idxs[D] = { static_cast<IndexT>(indices)... };
        IndexT offset = 0;
        for (int d = 0; d < D; ++d) {
            jt_code_check_bounds(d, static_cast<long long>(idxs[d]),
                                 static_cast<long long>(shape[d]));
            offset += idxs[d] * stride[d];
        }
        return ptr[offset];
    }

    template <typename... Idx>
    JT_TV_HD T& at(Idx... indices) const {
        static_assert(sizeof...(Idx) == D,
                      "TensorView::at() rank mismatch: expected D indices");
        const IndexT idxs[D] = { static_cast<IndexT>(indices)... };
        IndexT offset = 0;
        for (int d = 0; d < D; ++d) {
            detail::jt_code_check_bounds_always(d, static_cast<long long>(idxs[d]),
                                                static_cast<long long>(shape[d]));
            offset += idxs[d] * stride[d];
        }
        return ptr[offset];
    }

    JT_TV_HD T& operator[](IndexT linear_idx) const {
        jt_code_check_bounds(0, static_cast<long long>(linear_idx),
                             static_cast<long long>(numel()));
        return ptr[linear_idx];
    }

    template <typename U = T,
              typename detail::tv_enable_if<!detail::tv_is_const<U>::value, int>::type = 0>
    JT_TV_HD operator TensorView<const U, D, IndexT>() const noexcept {
        TensorView<const U, D, IndexT> res;
        res.ptr = ptr;
        for (int d = 0; d < D; ++d) {
            res.shape[d] = shape[d];
            res.stride[d] = stride[d];
        }
        return res;
    }
};

template <typename T, typename IndexT>
struct TensorView<T, 0, IndexT> {
    using value_type = T;
    using index_type = IndexT;

    T* ptr = nullptr;

    JT_TV_CONSTEXPR_HD int rank() const noexcept { return 0; }

    JT_TV_HD T* data() const noexcept { return ptr; }

    JT_TV_CONSTEXPR_HD IndexT numel() const noexcept { return 1; }

    JT_TV_HD T& operator()() const noexcept {
        return *ptr;
    }

    JT_TV_HD T& at() const noexcept {
        return *ptr;
    }

    JT_TV_HD T& operator[](IndexT linear_idx) const {
        jt_code_check_bounds(0, static_cast<long long>(linear_idx), 1LL);
        return ptr[linear_idx];
    }

    template <typename U = T,
              typename detail::tv_enable_if<!detail::tv_is_const<U>::value, int>::type = 0>
    JT_TV_HD operator TensorView<const U, 0, IndexT>() const noexcept {
        TensorView<const U, 0, IndexT> res;
        res.ptr = ptr;
        return res;
    }
};

} // namespace jittor

#undef JT_TV_HD
#undef JT_TV_CONSTEXPR_HD
