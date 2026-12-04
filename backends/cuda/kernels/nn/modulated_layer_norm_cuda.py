"""Vectorized CUDA inference fast path for modulated LayerNorm."""

import functools
import math

from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs
from jittor._runtime.dispatch import optional_kernel


_PACK_HEADER = """
template <typename T>
struct alignas(16) JtModulatedNormPack {
    T values[8];
};
"""


def _resolve_mod_layout(x_shape, mod_shape):
    """Return ``(mod_rows, rows_per_mod)`` or ``None`` if unsupported."""
    hidden = x_shape[-1]
    if not mod_shape or mod_shape[-1] != hidden:
        return None
    total_rows = 1
    for s in x_shape[:-1]:
        total_rows *= s
    mod_rows = 1
    for s in mod_shape[:-1]:
        mod_rows *= s
    if mod_rows == 1:
        return 1, total_rows
    if mod_rows == total_rows and tuple(mod_shape) == tuple(x_shape):
        return total_rows, 1
    if len(x_shape) == 3:
        b, seq, _ = x_shape
        if mod_rows == b and mod_shape in ((b, hidden), (b, 1, hidden)):
            return b, seq
    return None


def _strided_modulation_operand(value, hidden, rows):
    """Find the dense storage and row pitch of a uniformly strided view."""
    strides = tuple(value._storage_strides())
    if strides[-1] != 1:
        return None
    pitch, outer = hidden, 1
    for extent, stride in reversed(tuple(zip(value.shape[:-1], strides[:-1]))):
        if extent == 1:
            continue
        if outer == 1:
            pitch = stride
            if pitch < hidden:
                return None
        elif stride != outer * pitch:
            return None
        outer *= extent

    root = value
    while not root._storage_is_contiguous():
        parent = root._view_base_object()
        if parent is None:
            if root.is_finished or not root._producer_is_view():
                return None
            parent = root._input(0)
        if parent is None or parent.var_ptr == root.var_ptr:
            return None
        root = parent
    offset = value._storage_offset() - root._storage_offset()
    if root.dtype != value.dtype or offset < 0 or offset + (rows - 1) * pitch + hidden > root.numel():
        return None
    return root, pitch, offset


def _modulated_layer_norm_contract(x, scale, shift, eps, output_dtype=None):
    import jittor as jt
    if not all(isinstance(value, jt.Var) for value in (x, scale, shift)):
        return None
    if _output_requires_grad((x, scale, shift)):
        return None
    dtype = _jittor_dtype_name(x.dtype)
    if dtype not in ("bfloat16", "float16", "float32"):
        return None
    modulation_dtype = _jittor_dtype_name(scale.dtype)
    if modulation_dtype != _jittor_dtype_name(shift.dtype):
        return None
    if output_dtype is None:
        if modulation_dtype != dtype:
            return None
        output_dtype = dtype
    elif (dtype not in ("bfloat16", "float16") or modulation_dtype not in (dtype, "float32")
          or output_dtype not in (dtype, "float32") or jt.flags.amp_reg):
        return None
    try:
        x_shape = tuple(int(size) for size in x.shape)
        scale_shape = tuple(int(size) for size in scale.shape)
        shift_shape = tuple(int(size) for size in shift.shape)
        eps_value = float(eps)
    except (TypeError, ValueError, OverflowError):
        return None
    if len(x_shape) not in (2, 3) or any(size <= 0 for size in x_shape):
        return None
    if not math.isfinite(eps_value) or eps_value <= 0.0:
        return None
    sc_layout = _resolve_mod_layout(x_shape, scale_shape)
    sh_layout = _resolve_mod_layout(x_shape, shift_shape)
    if sc_layout is None or sh_layout is None or sc_layout != sh_layout:
        return None
    mod_rows, rows_per_mod = sc_layout
    return x_shape[-1], mod_rows, rows_per_mod, eps_value, output_dtype


def _supports_modulated_layer_norm(x, scale, shift, eps, one_plus=True, ignore_consumer=None):
    return _modulated_layer_norm_contract(x, scale, shift, eps) is not None


def _mod_mode_from_layout(mod_rows, rows_per_mod, total_rows):
    if mod_rows == 1:
        return 0
    if mod_rows == total_rows and rows_per_mod == 1:
        return 2
    return 1


def _mod_idx_expr(mode, rpm_var):
    if mode == 0:
        return "0LL"
    if mode == 1:
        return f"(row / {rpm_var})"
    return "row"


@functools.lru_cache(maxsize=512)
def _modulated_ln_source(
    hidden,
    one_plus,
    mod_mode,
    many_rows,
    additive,
    mixed,
    res_mode=0,
    gate1_mode=0,
    gate2_mode=0,
    gate_additive=False,
):
    """Build vectorized + register-cached CUDA kernel for modulated LayerNorm.

    ``mod_mode``: 0 = broadcast single row, 1 = per-batch (row / rows_per_mod),
    2 = per-row (row).
    ``res_mode``:
      0 = plain modulated LayerNorm(x)
      1 = fused residual (a + b) -> (y, res_out)
      2 = fused gated residual (a + g1 * b) -> (y, res_out)
      3 = fused dual gated residual ((a + g1 * b1) + g2 * b2) -> (y, res_out)
      4 = fused mixed FP32 gated residual cast(float(a) + float(g1) * float(b)) -> (y, res_out)
    """
    from jittor.backends.cuda.kernels.nn.layer_norm_cuda import _ln_vec_threads
    vec2_n, vec2_t, vec2_w = _ln_vec_threads(hidden, 8)
    if many_rows and vec2_n > 0:
        if 128 <= vec2_n <= 256:
            # More blocks can share an SM when each row fits in four vectors
            # per thread. Retain the wider block for latency-bound grids.
            vec2_t, vec2_w = 64, 2
        elif vec2_n > 256:
            # Pick a warp-aligned block size that evenly divides vec2_n with
            # <= 4 vectors per thread (e.g. 384 -> 128x3, 640 -> 160x4) so no
            # warps sit idle on the final vector iteration and more blocks can
            # overlap memory latency on each SM.
            for per in (3, 4):
                if vec2_n % per == 0:
                    cand = vec2_n // per
                    if 64 <= cand <= 256 and cand % 32 == 0:
                        vec2_t, vec2_w = cand, cand // 32
                        break
    vec4_n, vec4_t, vec4_w = _ln_vec_threads(hidden, 4)
    mod_idx_expr = _mod_idx_expr(mod_mode, "rows_per_mod")
    g1_idx_expr = _mod_idx_expr(gate1_mode, "rows_per_g1")
    g2_idx_expr = _mod_idx_expr(gate2_mode, "rows_per_g2")
    one_plus_int = 1 if one_plus else 0
    compute = "float" if mixed else "in1_type"

    base_idx = 5 if additive else 3
    b1_t = f"in{base_idx}_type"
    g1_t = f"in{base_idx + 1}_type"
    b2_t = f"in{base_idx + 2}_type"
    g2_t = f"in{base_idx + 3}_type"
    ga_t = f"in{base_idx + 2}_type"

    additive_args = (
        "const in3_type* scale_add, const in4_type* shift_add, "
        "long long rows_per_add, long long scale_add_pitch, long long shift_add_pitch, "
        if additive else ""
    )
    res_args = ""
    if res_mode == 1:
        res_args = f"out1_type* __restrict__ res_out, const {b1_t}* __restrict__ res_b1, "
    elif res_mode == 2:
        res_args = (
            f"out1_type* __restrict__ res_out, const {b1_t}* __restrict__ res_b1, "
            f"const {g1_t}* __restrict__ gate1, long long rows_per_g1, long long g1_pitch, "
        )
    elif res_mode == 3:
        res_args = (
            f"out1_type* __restrict__ res_out, const {b1_t}* __restrict__ res_b1, "
            f"const {g1_t}* __restrict__ gate1, long long rows_per_g1, long long g1_pitch, "
            f"const {b2_t}* __restrict__ res_b2, "
            f"const {g2_t}* __restrict__ gate2, long long rows_per_g2, long long g2_pitch, "
        )
    elif res_mode == 4:
        ga_arg = (
            f"const {ga_t}* __restrict__ gate1_add, long long rows_per_ga, long long ga_pitch, "
            if gate_additive else ""
        )
        res_args = (
            f"out1_type* __restrict__ res_out, const {b1_t}* __restrict__ res_b1, "
            f"const {g1_t}* __restrict__ gate1, long long rows_per_g1, long long g1_pitch, {ga_arg}"
        )

    select_add_row = """
        scale_add += (row / rows_per_add) * scale_add_pitch;
        shift_add += (row / rows_per_add) * shift_add_pitch;
    """ if additive else ""
    select_res_row = ""
    if res_mode in (2, 3, 4):
        select_res_row += f"        gate1 += ({g1_idx_expr}) * g1_pitch;\n"
    if res_mode == 3:
        select_res_row += f"        gate2 += ({g2_idx_expr}) * g2_pitch;\n"
    if res_mode == 4 and gate_additive:
        select_res_row += "        gate1_add += (row / rows_per_ga) * ga_pitch;\n"

    load_add_pack = """
        auto scale_extra = reinterpret_cast<const JtModulatedNormPack<in3_type>*>(scale_add)[v];
        auto shift_extra = reinterpret_cast<const JtModulatedNormPack<in4_type>*>(shift_add)[v];
    """ if additive else ""
    scale_vec = "static_cast<float>(sc.values[k])"
    shift_vec = "static_cast<float>(sh.values[k])"
    scale_one = "static_cast<float>(scale[d])"
    shift_one = "static_cast<float>(shift[d])"
    if additive:
        scale_vec += " + static_cast<float>(scale_extra.values[k])"
        shift_vec += " + static_cast<float>(shift_extra.values[k])"
        scale_one += " + static_cast<float>(scale_add[d])"
        shift_one += " + static_cast<float>(shift_add[d])"
    additive_launch = """
        const auto* scale_add = in3_p + (long long)data["scale_add_offset"];
        const auto* shift_add = in4_p + (long long)data["shift_add_offset"];
        long long rows_per_add = (long long)data["rows_per_add"];
        long long scale_add_pitch = (long long)data["scale_add_pitch"];
        long long shift_add_pitch = (long long)data["shift_add_pitch"];
        aligned16 &= ((((size_t)scale_add | (size_t)shift_add |
                        (size_t)scale_add_pitch * sizeof(in3_type) |
                        (size_t)shift_add_pitch * sizeof(in4_type)) & 15u) == 0);
    """ if additive else ""
    extra_launch_args = ("scale_add, shift_add, rows_per_add, scale_add_pitch, shift_add_pitch, "
                         if additive else "")

    res_launch = ""
    res_launch_args = ""
    if res_mode == 1:
        res_launch = f"""
        const auto* res_b1 = in{base_idx}_p;
        aligned16 &= ((((size_t)out1_p | (size_t)res_b1) & 15u) == 0);
        """
        res_launch_args = "out1_p, res_b1, "
    elif res_mode == 2:
        res_launch = f"""
        const auto* res_b1 = in{base_idx}_p;
        const auto* gate1 = in{base_idx + 1}_p + (long long)data["g1_offset"];
        long long rows_per_g1 = (long long)data["rows_per_g1"];
        long long g1_pitch = (long long)data["g1_pitch"];
        aligned16 &= ((((size_t)out1_p | (size_t)res_b1 | (size_t)gate1 |
                        (size_t)g1_pitch * sizeof({g1_t})) & 15u) == 0);
        """
        res_launch_args = "out1_p, res_b1, gate1, rows_per_g1, g1_pitch, "
    elif res_mode == 3:
        res_launch = f"""
        const auto* res_b1 = in{base_idx}_p;
        const auto* gate1 = in{base_idx + 1}_p + (long long)data["g1_offset"];
        long long rows_per_g1 = (long long)data["rows_per_g1"];
        long long g1_pitch = (long long)data["g1_pitch"];
        const auto* res_b2 = in{base_idx + 2}_p;
        const auto* gate2 = in{base_idx + 3}_p + (long long)data["g2_offset"];
        long long rows_per_g2 = (long long)data["rows_per_g2"];
        long long g2_pitch = (long long)data["g2_pitch"];
        aligned16 &= ((((size_t)out1_p | (size_t)res_b1 | (size_t)gate1 |
                        (size_t)g1_pitch * sizeof({g1_t}) |
                        (size_t)res_b2 | (size_t)gate2 |
                        (size_t)g2_pitch * sizeof({g2_t})) & 15u) == 0);
        """
        res_launch_args = "out1_p, res_b1, gate1, rows_per_g1, g1_pitch, res_b2, gate2, rows_per_g2, g2_pitch, "
    elif res_mode == 4:
        ga_launch = ""
        ga_call = ""
        if gate_additive:
            ga_launch = f"""
        const auto* gate1_add = in{base_idx + 2}_p + (long long)data["ga_offset"];
        long long rows_per_ga = (long long)data["rows_per_ga"];
        long long ga_pitch = (long long)data["ga_pitch"];
        aligned16 &= ((((size_t)gate1_add | (size_t)ga_pitch * sizeof({ga_t})) & 15u) == 0);
            """
            ga_call = "gate1_add, rows_per_ga, ga_pitch, "
        res_launch = f"""
        const auto* res_b1 = in{base_idx}_p;
        const auto* gate1 = in{base_idx + 1}_p + (long long)data["g1_offset"];
        long long rows_per_g1 = (long long)data["rows_per_g1"];
        long long g1_pitch = (long long)data["g1_pitch"];
        aligned16 &= ((((size_t)out1_p | (size_t)res_b1 | (size_t)gate1 |
                        (size_t)g1_pitch * sizeof({g1_t})) & 15u) == 0);
        {ga_launch}
        """
        res_launch_args = f"out1_p, res_b1, gate1, rows_per_g1, g1_pitch, {ga_call}"

    vec2_res_ptrs = ""
    vec2_load_raw = "uint4 raw = x8[v];"
    if res_mode > 0:
        vec2_res_ptrs = f"""
            uint4* res8 = reinterpret_cast<uint4*>(res_out + row * {hidden}LL);
            const uint4* b1_8 = reinterpret_cast<const uint4*>(res_b1 + row * {hidden}LL);
        """
        if res_mode in (2, 3, 4):
            vec2_res_ptrs += f"            const auto* g1_8 = reinterpret_cast<const JtModulatedNormPack<{g1_t}>*>(gate1);\n"
        if res_mode == 3:
            vec2_res_ptrs += f"            const uint4* b2_8 = reinterpret_cast<const uint4*>(res_b2 + row * {hidden}LL);\n"
            vec2_res_ptrs += f"            const auto* g2_8 = reinterpret_cast<const JtModulatedNormPack<{g2_t}>*>(gate2);\n"
        if res_mode == 4 and gate_additive:
            vec2_res_ptrs += f"            const auto* ga_8 = reinterpret_cast<const JtModulatedNormPack<{ga_t}>*>(gate1_add);\n"

        if res_mode == 1:
            vec2_elem_expr = "res_pack.values[k] = in0_type(static_cast<float>(ap[k]) + static_cast<float>(bp[k]));"
            vec2_extra_loads = ""
        elif res_mode == 2:
            vec2_extra_loads = "auto g1p = g1_8[v];"
            vec2_elem_expr = (
                "in0_type p1 = in0_type(static_cast<float>(g1p.values[k]) * static_cast<float>(bp[k])); "
                "res_pack.values[k] = in0_type(static_cast<float>(ap[k]) + static_cast<float>(p1));"
            )
        elif res_mode == 3:
            vec2_extra_loads = (
                "auto g1p = g1_8[v]; uint4 b2_raw = b2_8[v]; "
                "const in0_type* b2p = reinterpret_cast<const in0_type*>(&b2_raw); "
                "auto g2p = g2_8[v];"
            )
            vec2_elem_expr = (
                "in0_type p1 = in0_type(static_cast<float>(g1p.values[k]) * static_cast<float>(bp[k])); "
                "in0_type t1 = in0_type(static_cast<float>(ap[k]) + static_cast<float>(p1)); "
                "in0_type p2 = in0_type(static_cast<float>(g2p.values[k]) * static_cast<float>(b2p[k])); "
                "res_pack.values[k] = in0_type(static_cast<float>(t1) + static_cast<float>(p2));"
            )
        else:  # res_mode == 4
            if gate_additive:
                vec2_extra_loads = "auto g1p = g1_8[v]; auto gap = ga_8[v];"
                gv_expr = "(static_cast<float>(g1p.values[k]) + static_cast<float>(gap.values[k]))"
            else:
                vec2_extra_loads = "auto g1p = g1_8[v];"
                gv_expr = "static_cast<float>(g1p.values[k])"
            vec2_elem_expr = (
                f"res_pack.values[k] = in0_type(static_cast<float>(ap[k]) + static_cast<float>(bp[k]) * {gv_expr});"
            )
        vec2_load_raw = f"""
                        uint4 a_raw = x8[v];
                        uint4 b_raw = b1_8[v];
                        const in0_type* ap = reinterpret_cast<const in0_type*>(&a_raw);
                        const in0_type* bp = reinterpret_cast<const in0_type*>(&b_raw);
                        {vec2_extra_loads}
                        JtModulatedNormPack<in0_type> res_pack;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {{
                            {vec2_elem_expr}
                        }}
                        uint4 raw = *reinterpret_cast<const uint4*>(&res_pack);
                        res8[v] = raw;
        """

    x_src_vec2 = "res8" if res_mode > 0 else "x8"
    x_src_scalar = "res_out" if res_mode > 0 else "x"

    scalar_pass1_body = f"sum += static_cast<float>(x[row * {hidden}LL + d]);"
    if res_mode == 1:
        scalar_pass1_body = (
            f"in0_type rv = in0_type(static_cast<float>(x[row * {hidden}LL + d]) + static_cast<float>(res_b1[row * {hidden}LL + d])); "
            f"res_out[row * {hidden}LL + d] = rv; sum += static_cast<float>(rv);"
        )
    elif res_mode == 2:
        scalar_pass1_body = (
            f"in0_type p1 = in0_type(static_cast<float>(gate1[d]) * static_cast<float>(res_b1[row * {hidden}LL + d])); "
            f"in0_type rv = in0_type(static_cast<float>(x[row * {hidden}LL + d]) + static_cast<float>(p1)); "
            f"res_out[row * {hidden}LL + d] = rv; sum += static_cast<float>(rv);"
        )
    elif res_mode == 3:
        scalar_pass1_body = (
            f"in0_type p1 = in0_type(static_cast<float>(gate1[d]) * static_cast<float>(res_b1[row * {hidden}LL + d])); "
            f"in0_type t1 = in0_type(static_cast<float>(x[row * {hidden}LL + d]) + static_cast<float>(p1)); "
            f"in0_type p2 = in0_type(static_cast<float>(gate2[d]) * static_cast<float>(res_b2[row * {hidden}LL + d])); "
            f"in0_type rv = in0_type(static_cast<float>(t1) + static_cast<float>(p2)); "
            f"res_out[row * {hidden}LL + d] = rv; sum += static_cast<float>(rv);"
        )
    elif res_mode == 4:
        gv_s = "(static_cast<float>(gate1[d]) + static_cast<float>(gate1_add[d]))" if gate_additive else "static_cast<float>(gate1[d])"
        scalar_pass1_body = (
            f"in0_type rv = in0_type(static_cast<float>(x[row * {hidden}LL + d]) + static_cast<float>(res_b1[row * {hidden}LL + d]) * {gv_s}); "
            f"res_out[row * {hidden}LL + d] = rv; sum += static_cast<float>(rv);"
        )

    vec4_res_ptrs = ""
    vec4_load_r = "float4 r = x4[v];"
    if res_mode in (1, 2, 3) and not mixed:
        vec4_res_ptrs = f"""
            float4* res4 = reinterpret_cast<float4*>(res_out + row * {hidden}LL);
            const float4* b1_4 = reinterpret_cast<const float4*>(res_b1 + row * {hidden}LL);
        """
        if res_mode in (2, 3):
            vec4_res_ptrs += "            const float4* g1_4 = reinterpret_cast<const float4*>(gate1);\n"
        if res_mode == 3:
            vec4_res_ptrs += f"            const float4* b2_4 = reinterpret_cast<const float4*>(res_b2 + row * {hidden}LL);\n"
            vec4_res_ptrs += "            const float4* g2_4 = reinterpret_cast<const float4*>(gate2);\n"
        if res_mode == 1:
            vec4_load_r = """
                        float4 a4 = x4[v], b4 = b1_4[v];
                        float4 r = make_float4(a4.x + b4.x, a4.y + b4.y, a4.z + b4.z, a4.w + b4.w);
                        res4[v] = r;
            """
        elif res_mode == 2:
            vec4_load_r = """
                        float4 a4 = x4[v], b4 = b1_4[v], g4 = g1_4[v];
                        float4 r = make_float4(a4.x + g4.x * b4.x, a4.y + g4.y * b4.y, a4.z + g4.z * b4.z, a4.w + g4.w * b4.w);
                        res4[v] = r;
            """
        elif res_mode == 3:
            vec4_load_r = """
                        float4 a4 = x4[v], b4 = b1_4[v], g4 = g1_4[v], b2 = b2_4[v], g2 = g2_4[v];
                        float4 r = make_float4(
                            (a4.x + g4.x * b4.x) + g2.x * b2.x,
                            (a4.y + g4.y * b4.y) + g2.y * b2.y,
                            (a4.z + g4.z * b4.z) + g2.z * b2.z,
                            (a4.w + g4.w * b4.w) + g2.w * b2.w);
                        res4[v] = r;
            """
    x_src_vec4 = "res4" if res_mode in (1, 2, 3) and not mixed else "x4"
    emit_vec4 = (not mixed) and (not additive) and (res_mode in (0, 1, 2, 3))
    # Each warp reduces the same partial sums in the packed 16-bit kernel.
    # Separate mean and variance buffers allow one block barrier per sum.
    return f"""
    __device__ __forceinline__ float mln_warp_sum(float v) {{
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        return v;
    }}
    __device__ __forceinline__ double mln_warp_sum_d(double v) {{
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        return v;
    }}
    __device__ __forceinline__ float mln_block_sum(float v, float* buf, int tid, int warps) {{
        int lane = tid & 31, warp = tid >> 5;
        v = mln_warp_sum(v);
        if (lane == 0) buf[warp] = v;
        __syncthreads();
        if (warp == 0) {{
            float t = lane < warps ? buf[lane] : 0.0f;
            t = mln_warp_sum(t);
            if (lane == 0) buf[0] = t;
        }}
        __syncthreads();
        return buf[0];
    }}
    __device__ __forceinline__ float mln_row_sum(float v, float* partial, int tid, int warps) {{
        const int lane = tid & 31;
        v = mln_warp_sum(v);
        if (lane == 0) partial[tid >> 5] = v;
        __syncthreads();
        float total = mln_warp_sum(lane < warps ? partial[lane] : 0.0f);
        return __shfl_sync(0xffffffff, total, 0);
    }}
    __device__ __forceinline__ double mln_block_sum_d(double v, double* buf, int tid, int warps) {{
        int lane = tid & 31, warp = tid >> 5;
        v = mln_warp_sum_d(v);
        if (lane == 0) buf[warp] = v;
        __syncthreads();
        if (warp == 0) {{
            double t = lane < warps ? buf[lane] : 0.0;
            t = mln_warp_sum_d(t);
            if (lane == 0) buf[0] = t;
        }}
        __syncthreads();
        return buf[0];
    }}
    __device__ __forceinline__ out0_type mln_modulate(float normalized, float scale, float shift) {{
        // The scale and shift have the normalization's arithmetic dtype.
        // In the mixed path all arithmetic stays FP32 up to the final store.
        {compute} nv = {compute}(normalized);
        {compute} ms = {compute}({one_plus_int} ? 1.0f + scale : scale);
        {compute} product = {compute}(static_cast<float>(nv) * static_cast<float>(ms));
        return out0_type(static_cast<float>(product) + shift);
    }}
    __device__ __noinline__ void mln_vec2b_double_fallback(
            const in0_type* __restrict__ x_src,
            const in1_type* __restrict__ scale,
            const in2_type* __restrict__ shift,
            {"const in3_type* __restrict__ scale_add, const in4_type* __restrict__ shift_add, " if additive else ""}out0_type* __restrict__ y,
            long long row, int tid, double eps,
            double* dwbuf, double* d_mean_p, double* d_inv_p) {{
        constexpr int kThreads = {vec2_t};
        constexpr int kWarps = {vec2_w};
        double dsum = 0.0;
        for (int d = tid; d < {hidden}; d += kThreads) dsum += static_cast<double>(x_src[row * {hidden}LL + d]);
        double dtot = mln_block_sum_d(dsum, dwbuf, tid, kWarps);
        if (tid == 0) *d_mean_p = dtot / {hidden}.0;
        __syncthreads();
        double dm = *d_mean_p, dvar = 0.0;
        for (int d = tid; d < {hidden}; d += kThreads) {{
            double df = static_cast<double>(x_src[row * {hidden}LL + d]) - dm;
            dvar += df * df;
        }}
        double dvtot = mln_block_sum_d(dvar, dwbuf, tid, kWarps);
        if (tid == 0) *d_inv_p = 1.0 / sqrt(dvtot / {hidden}.0 + eps);
        __syncthreads();
        double di = *d_inv_p;
        for (int d = tid; d < {hidden}; d += kThreads) {{
            float nv = static_cast<float>((static_cast<double>(x_src[row * {hidden}LL + d]) - dm) * di);
            y[row * {hidden}LL + d] = mln_modulate(nv, {scale_one}, {shift_one});
        }}
    }}
    __global__ __launch_bounds__({vec2_t}) static void mln_vec2b(
            const in0_type* __restrict__ x,
            const in1_type* __restrict__ scale,
            const in2_type* __restrict__ shift,
            {additive_args}out0_type* __restrict__ y,
            {res_args}long long rows_per_mod, long long scale_pitch, long long shift_pitch, double eps) {{
        if (sizeof(in0_type) == 2 && {vec2_n} > 0) {{
            constexpr int kVecN = {vec2_n};
            constexpr int kThreads = {vec2_t};
            constexpr int kWarps = {vec2_w};
            constexpr int kVecPer = (kVecN + kThreads - 1) / kThreads;
            constexpr bool kVecCache = kVecPer <= 4;
            long long row = blockIdx.x;
            long long mrow = {mod_idx_expr};
            scale += mrow * scale_pitch;
            shift += mrow * shift_pitch;
            {select_add_row}
            {select_res_row}
            int tid = threadIdx.x;
            __shared__ float means[kWarps], variances[kWarps];
            __shared__ double dwbuf[kWarps];
            __shared__ double d_mean, d_inv;
            const uint4* x8 = reinterpret_cast<const uint4*>(x + row * {hidden}LL);
            {vec2_res_ptrs}
            const auto* sc8 = reinterpret_cast<const JtModulatedNormPack<in1_type>*>(scale);
            const auto* sh8 = reinterpret_cast<const JtModulatedNormPack<in2_type>*>(shift);
            auto* y8 = reinterpret_cast<JtModulatedNormPack<out0_type>*>(y + row * {hidden}LL);
            uint4 cache[kVecCache && kVecPer > 0 ? kVecPer : 1];
            float sum = 0.0f;
            if (kVecCache) {{
                #pragma unroll
                for (int i = 0; i < kVecPer; ++i) {{
                    int v = tid + i * kThreads;
                    if (v < kVecN) {{
                        {vec2_load_raw}
                        cache[i] = raw;
                        const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) sum += static_cast<float>(vp[k]);
                    }}
                }}
            }} else {{
                for (int v = tid; v < kVecN; v += kThreads) {{
                    {vec2_load_raw}
                    const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) sum += static_cast<float>(vp[k]);
                }}
            }}
            const float total = mln_row_sum(sum, means, tid, kWarps);
            const float mean = total / {hidden}.0f;
            float vtot = INFINITY;
            if (isfinite(total)) {{
                float var = 0.0f;
                if (kVecCache) {{
                    #pragma unroll
                    for (int i = 0; i < kVecPer; ++i) {{
                        int v = tid + i * kThreads;
                        if (v < kVecN) {{
                            const in0_type* vp = reinterpret_cast<const in0_type*>(&cache[i]);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) {{
                                float d = static_cast<float>(vp[k]) - mean;
                                var += d * d;
                            }}
                        }}
                    }}
                }} else {{
                    for (int v = tid; v < kVecN; v += kThreads) {{
                        uint4 raw = {x_src_vec2}[v];
                        const in0_type* vp = reinterpret_cast<const in0_type*>(&raw);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {{
                            float d = static_cast<float>(vp[k]) - mean;
                            var += d * d;
                        }}
                    }}
                }}
                vtot = mln_row_sum(var, variances, tid, kWarps);
            }}
            if (isfinite(vtot)) {{
                const float inv = rsqrtf(vtot / {hidden}.0f + static_cast<float>(eps));
                if (kVecCache) {{
                    #pragma unroll
                    for (int i = 0; i < kVecPer; ++i) {{
                        int v = tid + i * kThreads;
                        if (v < kVecN) {{
                            const in0_type* xp = reinterpret_cast<const in0_type*>(&cache[i]);
                            auto sc = sc8[v];
                            auto sh = sh8[v];
                            {load_add_pack}
                            JtModulatedNormPack<out0_type> out_raw;
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) {{
                                out_raw.values[k] = mln_modulate(
                                    (static_cast<float>(xp[k]) - mean) * inv, {scale_vec}, {shift_vec});
                            }}
                            y8[v] = out_raw;
                        }}
                    }}
                }} else {{
                    for (int v = tid; v < kVecN; v += kThreads) {{
                        uint4 x_raw = {x_src_vec2}[v];
                        const in0_type* xp = reinterpret_cast<const in0_type*>(&x_raw);
                        auto sc = sc8[v];
                        auto sh = sh8[v];
                            {load_add_pack}
                        JtModulatedNormPack<out0_type> out_raw;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {{
                            out_raw.values[k] = mln_modulate(
                                (static_cast<float>(xp[k]) - mean) * inv, {scale_vec}, {shift_vec});
                        }}
                        y8[v] = out_raw;
                    }}
                }}
                return;
            }}
            mln_vec2b_double_fallback(
                {x_src_scalar}, scale, shift, {"scale_add, shift_add, " if additive else ""}y,
                row, tid, eps, dwbuf, &d_mean, &d_inv);
        }}
    }}
    __global__ __launch_bounds__({vec4_t}) static void mln_vec4b(
            const in0_type* __restrict__ x,
            const in1_type* __restrict__ scale,
            const in2_type* __restrict__ shift,
            out0_type* __restrict__ y,
            {res_args if emit_vec4 else ""}long long rows_per_mod, long long scale_pitch, long long shift_pitch, double eps) {{
        if ({1 if emit_vec4 else 0} && sizeof(in0_type) == 4 && sizeof(out0_type) == 4 && {vec4_n} > 0) {{
            constexpr int kVecN = {vec4_n};
            constexpr int kThreads = {vec4_t};
            constexpr int kWarps = {vec4_w};
            constexpr int kVecPer = (kVecN + kThreads - 1) / kThreads;
            constexpr bool kVecCache = kVecPer <= 4;
            long long row = blockIdx.x;
            long long mrow = {mod_idx_expr};
            scale += mrow * scale_pitch;
            shift += mrow * shift_pitch;
            {select_res_row if emit_vec4 else ""}
            int tid = threadIdx.x;
            __shared__ float wbuf[kWarps];
            __shared__ double dwbuf[kWarps];
            __shared__ float s_mean, s_inv;
            __shared__ double d_mean, d_inv;
            __shared__ int use_d;
            const float4* x4 = reinterpret_cast<const float4*>(x + row * {hidden}LL);
            {vec4_res_ptrs}
            const float4* sc4 = reinterpret_cast<const float4*>(scale);
            const float4* sh4 = reinterpret_cast<const float4*>(shift);
            float4* y4 = reinterpret_cast<float4*>(y + row * {hidden}LL);
            float4 cache[kVecCache && kVecPer > 0 ? kVecPer : 1];
            float sum = 0.0f;
            if (kVecCache) {{
                #pragma unroll
                for (int i = 0; i < kVecPer; ++i) {{
                    int v = tid + i * kThreads;
                    if (v < kVecN) {{
                        {vec4_load_r}
                        cache[i] = r;
                        sum += r.x + r.y + r.z + r.w;
                    }}
                }}
            }} else {{
                for (int v = tid; v < kVecN; v += kThreads) {{
                    {vec4_load_r}
                    sum += r.x + r.y + r.z + r.w;
                }}
            }}
            float total = mln_block_sum(sum, wbuf, tid, kWarps);
            if (tid == 0) {{
                use_d = !isfinite(total);
                if (!use_d) s_mean = total / {hidden}.0f;
            }}
            __syncthreads();
            if (!use_d) {{
                float mean = s_mean, var = 0.0f;
                if (kVecCache) {{
                    #pragma unroll
                    for (int i = 0; i < kVecPer; ++i) {{
                        int v = tid + i * kThreads;
                        if (v < kVecN) {{
                            float4 r = cache[i];
                            float dx = r.x - mean, dy = r.y - mean, dz = r.z - mean, dw = r.w - mean;
                            var += dx * dx + dy * dy + dz * dz + dw * dw;
                        }}
                    }}
                }} else {{
                    for (int v = tid; v < kVecN; v += kThreads) {{
                        float4 r = {x_src_vec4}[v];
                        float dx = r.x - mean, dy = r.y - mean, dz = r.z - mean, dw = r.w - mean;
                        var += dx * dx + dy * dy + dz * dz + dw * dw;
                    }}
                }}
                float vtot = mln_block_sum(var, wbuf, tid, kWarps);
                if (tid == 0) {{
                    use_d = !isfinite(vtot);
                    if (!use_d) s_inv = rsqrtf(vtot / {hidden}.0f + static_cast<float>(eps));
                }}
                __syncthreads();
            }}
            if (!use_d) {{
                float mean = s_mean, inv = s_inv;
                if (kVecCache) {{
                    #pragma unroll
                    for (int i = 0; i < kVecPer; ++i) {{
                        int v = tid + i * kThreads;
                        if (v < kVecN) {{
                            float4 r = cache[i], sc = sc4[v], sh = sh4[v];
                            float s0 = {one_plus_int} ? (1.0f + sc.x) : sc.x;
                            float s1 = {one_plus_int} ? (1.0f + sc.y) : sc.y;
                            float s2 = {one_plus_int} ? (1.0f + sc.z) : sc.z;
                            float s3 = {one_plus_int} ? (1.0f + sc.w) : sc.w;
                            y4[v] = make_float4(
                                ((r.x - mean) * inv) * s0 + sh.x,
                                ((r.y - mean) * inv) * s1 + sh.y,
                                ((r.z - mean) * inv) * s2 + sh.z,
                                ((r.w - mean) * inv) * s3 + sh.w);
                        }}
                    }}
                }} else {{
                    for (int v = tid; v < kVecN; v += kThreads) {{
                        float4 r = {x_src_vec4}[v], sc = sc4[v], sh = sh4[v];
                        float s0 = {one_plus_int} ? (1.0f + sc.x) : sc.x;
                        float s1 = {one_plus_int} ? (1.0f + sc.y) : sc.y;
                        float s2 = {one_plus_int} ? (1.0f + sc.z) : sc.z;
                        float s3 = {one_plus_int} ? (1.0f + sc.w) : sc.w;
                        y4[v] = make_float4(
                            ((r.x - mean) * inv) * s0 + sh.x,
                            ((r.y - mean) * inv) * s1 + sh.y,
                            ((r.z - mean) * inv) * s2 + sh.z,
                            ((r.w - mean) * inv) * s3 + sh.w);
                    }}
                }}
                return;
            }}
            double dsum = 0.0;
            for (int d = tid; d < {hidden}; d += kThreads) dsum += static_cast<double>({x_src_scalar if emit_vec4 else "x"}[row * {hidden}LL + d]);
            double dtot = mln_block_sum_d(dsum, dwbuf, tid, kWarps);
            if (tid == 0) d_mean = dtot / {hidden}.0;
            __syncthreads();
            double dm = d_mean, dvar = 0.0;
            for (int d = tid; d < {hidden}; d += kThreads) {{
                double df = static_cast<double>({x_src_scalar if emit_vec4 else "x"}[row * {hidden}LL + d]) - dm;
                dvar += df * df;
            }}
            double dvtot = mln_block_sum_d(dvar, dwbuf, tid, kWarps);
            if (tid == 0) d_inv = 1.0 / sqrt(dvtot / {hidden}.0 + eps);
            __syncthreads();
            double di = d_inv;
            for (int d = tid; d < {hidden}; d += kThreads) {{
                float nv = static_cast<float>((static_cast<double>({x_src_scalar if emit_vec4 else "x"}[row * {hidden}LL + d]) - dm) * di);
                float sv = static_cast<float>(scale[d]);
                float ms = {one_plus_int} ? (1.0f + sv) : sv;
                y[row * {hidden}LL + d] = out0_type(nv * ms + static_cast<float>(shift[d]));
            }}
        }}
    }}
    __global__ static void mln_scalar(
            const in0_type* __restrict__ x,
            const in1_type* __restrict__ scale,
            const in2_type* __restrict__ shift,
            {additive_args}out0_type* __restrict__ y,
            {res_args}long long rows_per_mod, long long scale_pitch, long long shift_pitch, double eps) {{
        long long row = blockIdx.x;
        long long mrow = {mod_idx_expr};
        scale += mrow * scale_pitch;
        shift += mrow * shift_pitch;
        {select_add_row}
        {select_res_row}
        int tid = threadIdx.x;
        __shared__ float wbuf[4];
        __shared__ double dwbuf[4];
        __shared__ float s_mean, s_inv;
        __shared__ double d_mean, d_inv;
        __shared__ int use_d;
        float sum = 0.0f;
        for (int d = tid; d < {hidden}; d += 128) {{
            {scalar_pass1_body}
        }}
        float total = mln_block_sum(sum, wbuf, tid, 4);
        if (tid == 0) {{
            use_d = !isfinite(total);
            if (!use_d) s_mean = total / {hidden}.0f;
        }}
        __syncthreads();
        if (!use_d) {{
            float mean = s_mean, var = 0.0f;
            for (int d = tid; d < {hidden}; d += 128) {{
                float df = static_cast<float>({x_src_scalar}[row * {hidden}LL + d]) - mean;
                var += df * df;
            }}
            float vtot = mln_block_sum(var, wbuf, tid, 4);
            if (tid == 0) {{
                use_d = !isfinite(vtot);
                if (!use_d) s_inv = rsqrtf(vtot / {hidden}.0f + static_cast<float>(eps));
            }}
            __syncthreads();
        }}
        if (use_d) {{
            double dsum = 0.0;
            for (int d = tid; d < {hidden}; d += 128) dsum += static_cast<double>({x_src_scalar}[row * {hidden}LL + d]);
            double dtot = mln_block_sum_d(dsum, dwbuf, tid, 4);
            if (tid == 0) d_mean = dtot / {hidden}.0;
            __syncthreads();
            double dm = d_mean, dvar = 0.0;
            for (int d = tid; d < {hidden}; d += 128) {{
                double df = static_cast<double>({x_src_scalar}[row * {hidden}LL + d]) - dm;
                dvar += df * df;
            }}
            double dvtot = mln_block_sum_d(dvar, dwbuf, tid, 4);
            if (tid == 0) d_inv = 1.0 / sqrt(dvtot / {hidden}.0 + eps);
            __syncthreads();
        }}
        for (int d = tid; d < {hidden}; d += 128) {{
            float nf = use_d
                ? static_cast<float>((static_cast<double>({x_src_scalar}[row * {hidden}LL + d]) - d_mean) * d_inv)
                : (static_cast<float>({x_src_scalar}[row * {hidden}LL + d]) - s_mean) * s_inv;
            y[row * {hidden}LL + d] = mln_modulate(nf, {scale_one}, {shift_one});
        }}
    }}
    double eps = data["eps"];
    long long rows = in0->num / {hidden};
    long long rows_per_mod = (long long)data["rows_per_mod"];
    long long scale_pitch = (long long)data["scale_pitch"];
    long long shift_pitch = (long long)data["shift_pitch"];
    const auto* scale = in1_p + (long long)data["scale_offset"];
    const auto* shift = in2_p + (long long)data["shift_offset"];
    bool aligned16 = ((((size_t)in0_p | (size_t)scale | (size_t)shift | (size_t)out0_p |
                        (size_t)scale_pitch * sizeof(in1_type) |
                        (size_t)shift_pitch * sizeof(in2_type)) & 15u) == 0);
    {additive_launch}
    {res_launch}
    if (rows > 0) {{
        if (sizeof(in0_type) == 2 && {vec2_n} > 0 && aligned16) {{
            mln_vec2b<<<(unsigned)rows, {vec2_t}>>>(
                in0_p, scale, shift, {extra_launch_args}out0_p, {res_launch_args}rows_per_mod, scale_pitch, shift_pitch, eps);
        }} else if ({1 if emit_vec4 else 0} && sizeof(in0_type) == 4 && sizeof(out0_type) == 4 && {vec4_n} > 0 && aligned16) {{
            mln_vec4b<<<(unsigned)rows, {vec4_t}>>>(
                in0_p, scale, shift, out0_p, {res_launch_args if emit_vec4 else ""}rows_per_mod, scale_pitch, shift_pitch, eps);
        }} else {{
            mln_scalar<<<(unsigned)rows, 128>>>(
                in0_p, scale, shift, {extra_launch_args}out0_p, {res_launch_args}rows_per_mod, scale_pitch, shift_pitch, eps);
        }}
    }}
    CHECK(0 == cudaGetLastError());
    """


@optional_kernel("nn.layer_norm.modulated", ("cuda", "rocm_legacy", "corex_legacy"),
                 dtypes=("bfloat16", "float16", "float32"),
                 supports=_supports_modulated_layer_norm)
def _modulated_layer_norm_no_grad_cuda(x, scale, shift, eps, one_plus=True, ignore_consumer=None):
    """Fuse inference LayerNorm with per-channel scale and shift."""
    import jittor as jt

    # If an auto-flush materialized ``x = src.float()`` before the trailing
    # modulation ran, ``x._producer_unary()`` is gone, but ``x._jt_widen_src``
    # still records the unmodified BF16/FP16 source. Route through the mixed
    # kernel (so additive modulation slices stay unfused and a trailing
    # ``.type_as(src)`` narrows cleanly to BF16/FP16).
    if (jt.flags.no_grad and not jt.flags.amp_reg
            and _jittor_dtype_name(x.dtype) == "float32"):
        widen = getattr(x, "_jt_widen_src", None)
        if (widen is not None and isinstance(widen[0], jt.Var)
                and _jittor_dtype_name(widen[0].dtype) in ("bfloat16", "float16")
                and tuple(widen[0].shape) == tuple(x.shape)
                and (widen[0].var_ptr, widen[0]._saved_storage_version()) == widen[1]):
            src = widen[0]
            fused = _modulated_layer_norm_code(
                src, scale, shift, eps, one_plus, output_dtype="float32")
            if fused is not None:
                operands = (src, scale, shift)
                fused._jt_modulated_ln_cast = (
                    (fused.var_ptr, fused._saved_storage_version()),
                    operands,
                    tuple((t.var_ptr, t._saved_storage_version()) for t in operands),
                    eps,
                    bool(one_plus),
                )
                return fused
    return _modulated_layer_norm_code(x, scale, shift, eps, one_plus, ignore_consumer=ignore_consumer)


@optional_kernel("nn.layer_norm.modulated.mixed", "cuda")
def _mixed_modulated_layer_norm(x, scale, shift, eps, one_plus=True, *, output_dtype, ignore_consumer=None):
    """Normalize narrow inputs in FP32 and store in the requested dtype."""
    return _modulated_layer_norm_code(x, scale, shift, eps, one_plus, output_dtype, ignore_consumer=ignore_consumer)


def _additive_mod_terms(tensor):
    """Unwrap a pending FP32 slice-of-add or broadcast-add modulation operand.

    Matches both ``_pending_slice_of_float_add`` (a slice of ``table + temb.float()``)
    and ``a.float() + b.float()`` (produced by ``_read_broadcast_add_slice`` when
    a modulation slice is used in a gated residual).
    """
    from jittor.ops.shape_ops import _pending_slice_of_float_add

    terms = _pending_slice_of_float_add(tensor)
    if terms is not None:
        return terms
    if (tensor.is_finished or _jittor_dtype_name(tensor.dtype) != "float32"
            or tensor._producer_op() != "binary.add"):
        return None
    ins = tensor._inputs()
    if len(ins) != 2:
        return None
    unwrapped = []
    for inp in ins:
        cur = _unwrap_broadcast(inp)
        if not cur.is_finished and cur._producer_unary() == "float32":
            c_ins = cur._inputs()
            if len(c_ins) == 1 and _jittor_dtype_name(c_ins[0].dtype) in ("bfloat16", "float16", "float32"):
                cur = c_ins[0]
        if _jittor_dtype_name(cur.dtype) not in ("bfloat16", "float16", "float32"):
            return None
        unwrapped.append(cur)
    return unwrapped[0], unwrapped[1]


def _additive_modulation_layout(x_shape, scale, shift, expected):
    scale_terms = _additive_mod_terms(scale)
    shift_terms = _additive_mod_terms(shift)
    if scale_terms is None or shift_terms is None:
        return None
    # The two operands may appear in either order. Drive the row axis with
    # the less broadcast operand and keep the other at its original pitch.
    scale, scale_add = sorted(scale_terms, key=lambda term: term.numel(), reverse=True)
    shift, shift_add = sorted(shift_terms, key=lambda term: term.numel(), reverse=True)
    if any(_resolve_mod_layout(x_shape, tuple(term.shape)) != expected for term in (scale, shift)):
        return None
    bias_layout = _resolve_mod_layout(x_shape, tuple(scale_add.shape))
    if bias_layout is None or bias_layout != _resolve_mod_layout(x_shape, tuple(shift_add.shape)):
        return None
    rows, rows_per_add = bias_layout
    hidden = x_shape[-1]
    a = _strided_modulation_operand(scale_add, hidden, rows)
    b = _strided_modulation_operand(shift_add, hidden, rows)
    if a is None or b is None:
        return None
    return scale, shift, a, b, rows_per_add


def _unwrap_broadcast(value):
    cur = value
    for _ in range(4):
        if cur._producer_name() == "broadcast_to":
            ins = cur._inputs()
            if len(ins) == 1:
                cur = ins[0]
                continue
        break
    return cur


def _is_dense_same(var, shape, dtype):
    return (
        tuple(int(s) for s in var.shape) == shape
        and _jittor_dtype_name(var.dtype) == dtype
        and var._storage_is_contiguous()
    )


def _match_gated_term(term, x_shape, x_dtype, allow_fp32_gate=False):
    if term.is_finished or term._producer_op() != "binary.multiply":
        return None
    ins = term._inputs()
    if len(ins) != 2:
        return None
    for cand_b, cand_g in ((ins[0], ins[1]), (ins[1], ins[0])):
        b = cand_b
        if allow_fp32_gate and b._producer_unary() == "float32":
            b_ins = b._inputs()
            if len(b_ins) == 1:
                b = b_ins[0]
        if not _is_dense_same(b, x_shape, x_dtype):
            continue
        g = _unwrap_broadcast(cand_g)
        g_dtype = _jittor_dtype_name(g.dtype)
        expected_g_dtype = "float32" if allow_fp32_gate else x_dtype
        if g_dtype != expected_g_dtype:
            continue
        layout = _resolve_mod_layout(x_shape, tuple(int(s) for s in g.shape))
        if layout is None:
            continue
        return b, g, layout
    return None


def _pack_mod_operand(tensor, hidden, mod_rows):
    layout = _strided_modulation_operand(tensor, hidden, mod_rows)
    return layout or (tensor.reshape((mod_rows, hidden)), hidden, 0)


def _match_modulated_ln_residual(x, x_shape, x_dtype, total_rows, mixed, ignore_consumer):
    import jittor as jt

    if not jt.core._can_replace_pending_var(x, ignore_consumer):
        return None
    hidden = x_shape[-1]

    # Case 4 (Wan mixed FP32 gated residual):
    #   x = cast(bf16/fp16)(add(cast_fp32(a), mul(cast_fp32(b), gate_fp32)))
    if mixed and x_dtype in ("bfloat16", "float16") and x._producer_unary() == x_dtype:
        w_ins = x._inputs()
        if len(w_ins) == 1:
            w = w_ins[0]
            if (not w.is_finished and _jittor_dtype_name(w.dtype) == "float32"
                    and w._producer_op() == "binary.add"):
                add_ins = w._inputs()
                if len(add_ins) == 2:
                    for cand_a, cand_prod in ((add_ins[0], add_ins[1]), (add_ins[1], add_ins[0])):
                        if cand_a._producer_unary() != "float32":
                            continue
                        a_ins = cand_a._inputs()
                        if len(a_ins) != 1 or not _is_dense_same(a_ins[0], x_shape, x_dtype):
                            continue
                        gm = _match_gated_term(cand_prod, x_shape, x_dtype, allow_fp32_gate=True)
                        if gm is None:
                            continue
                        b1, gate1, (g1_rows, g1_rpm) = gm
                        g1_mode = _mod_mode_from_layout(g1_rows, g1_rpm, total_rows)
                        ga_extra = None
                        ga_terms = _additive_mod_terms(gate1)
                        if ga_terms is not None:
                            g_main, g_add = sorted(ga_terms, key=lambda t: t.numel(), reverse=True)
                            if _resolve_mod_layout(x_shape, tuple(int(s) for s in g_main.shape)) == (g1_rows, g1_rpm):
                                ga_layout = _resolve_mod_layout(x_shape, tuple(int(s) for s in g_add.shape))
                                if ga_layout is not None:
                                    g_main_strided = _strided_modulation_operand(g_main, hidden, g1_rows)
                                    ga_strided = _strided_modulation_operand(g_add, hidden, ga_layout[0])
                                    if g_main_strided is not None and ga_strided is not None:
                                        gate1 = g_main
                                        ga_extra = (ga_strided, ga_layout[1])
                        g1_packed = _pack_mod_operand(gate1, hidden, g1_rows)
                        res_inputs = [b1, g1_packed[0]]
                        res_data = {
                            "rows_per_g1": float(g1_rpm),
                            "g1_pitch": float(g1_packed[1]),
                            "g1_offset": float(g1_packed[2]),
                        }
                        if ga_extra is not None:
                            (ga_root, ga_pitch, ga_offset), ga_rpm = ga_extra
                            res_inputs.append(ga_root)
                            res_data.update({
                                "rows_per_ga": float(ga_rpm),
                                "ga_pitch": float(ga_pitch),
                                "ga_offset": float(ga_offset),
                            })
                        return (4, a_ins[0], res_inputs, res_data, g1_mode, 0, ga_extra is not None)
        return None

    if x._producer_op() != "binary.add":
        return None
    add_ins = x._inputs()
    if len(add_ins) != 2:
        return None
    lhs, rhs = add_ins

    # Case 3 (Dual gated residual): x = (a + g1 * b1) + g2 * b2
    for cand_inner, cand_prod2 in ((lhs, rhs), (rhs, lhs)):
        gm2 = _match_gated_term(cand_prod2, x_shape, x_dtype)
        if gm2 is None or cand_inner.is_finished or cand_inner._producer_op() != "binary.add":
            continue
        i_ins = cand_inner._inputs()
        if len(i_ins) != 2:
            continue
        for cand_a, cand_prod1 in ((i_ins[0], i_ins[1]), (i_ins[1], i_ins[0])):
            if not _is_dense_same(cand_a, x_shape, x_dtype):
                continue
            gm1 = _match_gated_term(cand_prod1, x_shape, x_dtype)
            if gm1 is None:
                continue
            b1, gate1, (g1_rows, g1_rpm) = gm1
            b2, gate2, (g2_rows, g2_rpm) = gm2
            g1_packed = _pack_mod_operand(gate1, hidden, g1_rows)
            g2_packed = _pack_mod_operand(gate2, hidden, g2_rows)
            return (
                3,
                cand_a,
                [b1, g1_packed[0], b2, g2_packed[0]],
                {
                    "rows_per_g1": float(g1_rpm),
                    "g1_pitch": float(g1_packed[1]),
                    "g1_offset": float(g1_packed[2]),
                    "rows_per_g2": float(g2_rpm),
                    "g2_pitch": float(g2_packed[1]),
                    "g2_offset": float(g2_packed[2]),
                },
                _mod_mode_from_layout(g1_rows, g1_rpm, total_rows),
                _mod_mode_from_layout(g2_rows, g2_rpm, total_rows),
                False,
            )

    # Case 2 (Single gated residual): x = a + g1 * b1
    for cand_a, cand_prod in ((lhs, rhs), (rhs, lhs)):
        if not _is_dense_same(cand_a, x_shape, x_dtype):
            continue
        gm1 = _match_gated_term(cand_prod, x_shape, x_dtype)
        if gm1 is None:
            continue
        b1, gate1, (g1_rows, g1_rpm) = gm1
        g1_packed = _pack_mod_operand(gate1, hidden, g1_rows)
        return (
            2,
            cand_a,
            [b1, g1_packed[0]],
            {
                "rows_per_g1": float(g1_rpm),
                "g1_pitch": float(g1_packed[1]),
                "g1_offset": float(g1_packed[2]),
            },
            _mod_mode_from_layout(g1_rows, g1_rpm, total_rows),
            0,
            False,
        )

    # Case 1 (Plain residual): x = a + b
    if _is_dense_same(lhs, x_shape, x_dtype) and _is_dense_same(rhs, x_shape, x_dtype):
        return (1, lhs, [rhs], {}, 0, 0, False)

    return None


def _modulated_layer_norm_code(x, scale, shift, eps, one_plus, output_dtype=None, ignore_consumer=None):
    import jittor as jt

    mixed = output_dtype is not None
    contract = _modulated_layer_norm_contract(x, scale, shift, eps, output_dtype)
    if contract is None:
        return None
    hidden, mod_rows, rows_per_mod, eps_value, output_dtype = contract
    total_rows = int(x.numel()) // hidden
    mod_mode = _mod_mode_from_layout(mod_rows, rows_per_mod, total_rows)
    from jittor._runtime.dispatch import dispatch_context

    is_cuda = dispatch_context(x, scale, shift).backend == "cuda"
    many_rows = total_rows >= 512 and is_cuda
    extra = {}
    extra_inputs = ()
    if mixed:
        layout = _additive_modulation_layout(tuple(x.shape), scale, shift, (mod_rows, rows_per_mod))
        if layout is not None:
            scale, shift, a, b, rows_per_add = layout
            extra_inputs = a[0], b[0]
            extra = {
                "scale_add_pitch": float(a[1]),
                "shift_add_pitch": float(b[1]),
                "scale_add_offset": float(a[2]),
                "shift_add_offset": float(b[2]),
                "rows_per_add": float(rows_per_add),
            }
    scale_layout = _strided_modulation_operand(scale, hidden, mod_rows)
    shift_layout = _strided_modulation_operand(shift, hidden, mod_rows)
    scale, scale_pitch, scale_offset = scale_layout or (scale.reshape((mod_rows, hidden)), hidden, 0)
    shift, shift_pitch, shift_offset = shift_layout or (shift.reshape((mod_rows, hidden)), hidden, 0)

    # Fuse pending residual / gated-residual add into the modulated LayerNorm
    # kernel (skip the temporary pre-narrow FP32 pass of mixed mode so
    # `_cast_if_needed` still sees the original pending residual).
    if is_cuda and (not mixed or output_dtype != "float32"):
        x_shape = tuple(int(s) for s in x.shape)
        x_dtype = _jittor_dtype_name(x.dtype)
        res_match = _match_modulated_ln_residual(x, x_shape, x_dtype, total_rows, mixed, ignore_consumer)
        if res_match is not None:
            res_mode, base_a, res_inputs, res_data, g1_mode, g2_mode, gate_add = res_match
            y, res_out = _stop_grad_outputs(jt.code(
                [x.shape, x.shape],
                [output_dtype, x_dtype],
                [base_a, scale, shift, *extra_inputs, *res_inputs],
                cuda_header=_PACK_HEADER,
                cuda_src=_modulated_ln_source(
                    hidden, bool(one_plus), mod_mode, many_rows, bool(extra_inputs), mixed,
                    res_mode=res_mode, gate1_mode=g1_mode, gate2_mode=g2_mode,
                    gate_additive=gate_add,
                ),
                data={
                    "eps": eps_value,
                    "rows_per_mod": float(rows_per_mod),
                    "scale_pitch": float(scale_pitch),
                    "shift_pitch": float(shift_pitch),
                    "scale_offset": float(scale_offset),
                    "shift_offset": float(shift_offset),
                    **extra,
                    **res_data,
                },
            ))
            if jt.core._replace_pending_var(x, res_out, ignore_consumer):
                return y

    return _stop_grad_outputs(jt.code(
        x.shape,
        output_dtype,
        [x, scale, shift, *extra_inputs],
        cuda_header=_PACK_HEADER,
        cuda_src=_modulated_ln_source(hidden, bool(one_plus), mod_mode, many_rows, bool(extra_inputs), mixed),
        data={
            "eps": eps_value,
            "rows_per_mod": float(rows_per_mod),
            "scale_pitch": float(scale_pitch),
            "shift_pitch": float(shift_pitch),
            "scale_offset": float(scale_offset),
            "shift_offset": float(shift_offset),
            **extra,
        },
    ))


__all__ = ["_modulated_layer_norm_no_grad_cuda"]
