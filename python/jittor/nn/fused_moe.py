"""Mixture-of-experts routing and expert compute.

A router scores every expert for every token, the top few win, and each winning
expert applies a SwiGLU feed-forward whose output is summed back with the router
weight. The two shapes that arise want different code: a single decoded token
touches exactly ``top_k`` experts and is best served by gathering just those
weights, while a prefill batch spreads across many experts and is best served by
grouping token rows by expert on the device.
"""

import jittor as jt


def _router_weights(router_logits, top_k, renormalize, scoring):
    """Top-k expert ids and their combine weights, per token."""
    logits = router_logits.float32()
    if scoring == "sigmoid":
        scores = logits.sigmoid()
    else:
        scores = jt.nn.softmax(logits, dim=-1)
    weights, ids = jt.topk(scores, top_k, dim=-1)
    if renormalize:
        weights = weights / (weights.sum(dim=-1, keepdims=True) + 1e-20)
    return weights, ids


def fused_moe(x, router_logits, w13, w2, top_k, renormalize=True,
              scoring="softmax"):
    """Route ``x`` to its top experts and combine their SwiGLU outputs.

    ``x`` is ``[tokens, hidden]``, ``router_logits`` is ``[tokens, experts]``,
    ``w13`` is ``[experts, 2 * intermediate, hidden]`` holding the gate and up
    projections stacked, and ``w2`` is ``[experts, hidden, intermediate]``.
    ``scoring`` is ``"softmax"`` or ``"sigmoid"``.

    Computed in float32 and cast back to ``x``'s dtype.
    """
    hidden = int(x.shape[1])
    intermediate = int(w13.shape[1]) // 2
    tokens = int(x.shape[0])
    if tokens == 0 or top_k == 0:
        return _EmptyMoE.apply(x, router_logits, w13, w2)
    weights, ids = _router_weights(router_logits, top_k, renormalize, scoring)

    if tokens == 1:
        inputs = x.float32()
        # One token: gather only the experts it chose, on device. Visiting all
        # experts would do E gemms of work for k experts' worth of result, and
        # reading the ids on the host to pick them would stall the queue.
        chosen = ids.reshape(-1)
        gate_up = w13[chosen].float32()
        down = w2[chosen].float32()
        repeated = inputs.reshape(1, hidden).broadcast(
            [int(chosen.shape[0]), hidden])
        hidden_states = jt.bmm(
            repeated.unsqueeze(1), gate_up.transpose(1, 2))
        activated = (jt.nn.silu(hidden_states[:, :, :intermediate])
                     * hidden_states[:, :, intermediate:])
        expert_out = jt.bmm(activated, down.transpose(1, 2)).reshape(-1, hidden)
        combined = (weights.reshape(-1, 1) * expert_out).sum(0, keepdims=True)
        return combined.cast(x.dtype)

    experts = int(router_logits.shape[1])
    if (tuple(router_logits.shape) != (tokens, experts)
            or tuple(w13.shape) != (experts, 2 * intermediate, hidden)
            or tuple(w2.shape) != (experts, hidden, intermediate)):
        raise ValueError("inconsistent fused_moe token or expert dimensions")
    if hidden == 0 or intermediate == 0:
        return _EmptyMoE.apply(x, router_logits, w13, w2)
    return _Prefill.apply(x, ids, weights, w13, w2).cast(x.dtype)


class _EmptyMoE(jt.Function):
    """Keep all four zero gradients connected without launching an empty grid."""

    def execute(self, *inputs):
        self.inputs = inputs
        return jt.zeros_like(inputs[0])

    def grad(self, dy):
        return tuple(jt.zeros_like(v) for v in self.inputs)


# One slot at a time gives each output row a single writer. The route table
# for a slot holds E+1 offsets, T row indices, then a count and (expert, start)
# pairs for the nonempty 16-row tiles. Only the tile schedule is CUDA-specific.
_PREFILL_CUDA_HEADER = r"""
namespace jittor {
__global__ static void moe_group(@ARGS_DEF) {
    @PRECALC
    const int s = blockIdx.x, n = in0_shape0, experts = in3_shape0;
    int *offset = &@out2(s, 0), *rows = offset + experts + 1;
    int *tiles = rows + n;
    const int tid = threadIdx.x, lane = tid % 32;
    for (int e = tid; e < experts; e += blockDim.x) offset[e] = 0;
    __syncthreads();
    for (int t = tid; t < n; t += blockDim.x)
        atomicAdd(offset + @in1(t,s), 1);
    __syncthreads();
    if (!tid) {
        int start = 0, count = 0;
        for (int e = 0; e < experts; ++e) {
            int end = start + offset[e];
            offset[e] = start;
            for (int r = start; r < end; r += 16) {
                tiles[1 + count*2] = e;
                tiles[2 + count*2] = r;
                ++count;
            }
            start = end;
        }
        offset[experts] = start;
        tiles[0] = count;
    }
    __syncthreads();
    // A stable scatter keeps the weight-gradient reduction in token order.
    for (int e = tid / 32; e < experts; e += blockDim.x / 32) {
        int pos = offset[e];
        if (pos == offset[e+1]) continue;
        for (int base = 0; base < n; base += 32) {
            int t = base + lane;
            bool hit = t < n && @in1(t,s) == e;
            unsigned mask = __ballot_sync(0xffffffff, hit);
            if (hit) rows[pos + __popc(mask & ((1u << lane)-1))] = t;
            pos += __popc(mask);
        }
    }
}

// Each warp computes four rows by 32 columns, pairing gate and up
// columns in the same lane. Convert weights only as they enter the tile.
template<bool Gate>
__global__ static void moe_project(@ARGS_DEF, int s, int begin) {
    @PRECALC
    const int n = in0_shape0, h = in0_shape1, mid = in4_shape2;
    const int *offset = &@out2(s,0), *rows = offset + in3_shape0 + 1;
    const int *tiles = rows + n;
    // A full tile accounts for at most 16 rows. At most one short
    // tile per expert can shift its index within this window.
    const int tile = begin / 16 + blockIdx.y;
    if (tile >= tiles[0]) return;
    const int e = tiles[1 + 2*tile], start = tiles[2 + 2*tile];
    const int limit = begin + out1_shape1;
    const int end = min(offset[e+1], limit);
    if (start >= end || start + 16 <= begin) return;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int inner = Gate ? h : mid, cols = Gate ? mid : h;
    const int col = blockIdx.x * (Gate ? 16 : 32);
    const int j0 = tid % 16, r0 = tid / 16;
    const bool save = out3_shape2 > 1;
    const int a = save ? s : 0;
    __shared__ float lhs[16][33], rhs[32][33];
    float acc[2][2] = {};
    for (int p = 0; p < inner; p += 32) {
        const int k = p + lane;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = warp + 4*i;
            float x = 0;
            if (start+r >= begin && start+r < end && k < inner) {
                int t = rows[start+r];
                x = Gate ? float(@in0(t,k)) : @out1(a,save ? t : start+r-begin,k);
            }
            lhs[r][lane] = x;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = warp + 4*i;
            int j = col + (Gate ? r % 16 : r);
            float w = 0;
            if (j < cols && k < inner)
                w = Gate ? float(@in3(e,j+(r/16)*mid,k)) : float(@in4(e,j,k));
            rhs[r][lane] = w;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                float x = lhs[r0+8*i][k];
                acc[i][0] = __fmaf_rn(x, rhs[j0][k], acc[i][0]);
                acc[i][1] = __fmaf_rn(x, rhs[j0+16][k], acc[i][1]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int r = start + r0 + 8*i;
        if (r < begin || r >= end || col+j0 >= cols) continue;
        int t = rows[r], j = col + j0;
        if (Gate) {
            float g = acc[i][0], u = acc[i][1];
            @out1(a,save ? t : r-begin,j) = (g * (1.f / (1.f + expf(-g)))) * u;
            if (save) {
                @out3(s,t,j) = g;
                @out3(s,t,mid+j) = u;
            }
        } else {
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                int c = j + 16*b;
                if (c >= cols) continue;
                if (save) @out3(s,t,2*mid+c) = acc[i][b];
                float prev = s ? @out0(t,c) : 0.f;
                @out0(t,c) = prev + @in2(t,s) * acc[i][b];
            }
        }
    }
}
}
"""

_PREFILL_CUDA = r"""
const int tiles = (out1_shape1+15)/16 + in3_shape0;
const int up = (in4_shape2+15)/16, down = (in0_shape1+31)/32;
moe_group<<<in1_shape1,256>>>(@ARGS);
for (int s = 0; s < in1_shape1; ++s) {
    for (int begin = 0; begin < in0_shape0; begin += out1_shape1) {
        moe_project<true><<<dim3(up, tiles),128>>>(@ARGS,s,begin);
        moe_project<false><<<dim3(down, tiles),128>>>(@ARGS,s,begin);
    }
}
"""

_PREFILL_CPU = r"""
const int n = in0_shape0, h = in0_shape1, mid = in4_shape2;
const int experts = in3_shape0;
const bool save = out3_shape2 > 1;
for (int s = 0; s < in1_shape1; ++s) {
    int *offset = &@out2(s,0), *rows = offset + experts + 1;
    std::fill(offset, offset+experts+1, 0);
    for (int t = 0; t < n; ++t) ++offset[@in1(t,s)];
    for (int e = 1; e <= experts; ++e) offset[e] += offset[e-1];
    for (int t = n-1; t >= 0; --t) rows[--offset[@in1(t,s)]] = t;
    const int a = save ? s : 0;
    for (int e = 0; e < experts; ++e)
    for (int r = offset[e]; r < offset[e+1]; ++r) {
        int t = rows[r];
        for (int j = 0; j < mid; ++j) {
            float g = 0, u = 0;
            for (int k = 0; k < h; ++k) {
                float x = float(@in0(t,k));
                g += x * float(@in3(e,j,k));
                u += x * float(@in3(e,j+mid,k));
            }
            @out1(a,save ? t : 0,j) = (g * (1.f / (1.f + expf(-g)))) * u;
            if (save) {
                @out3(s,t,j) = g;
                @out3(s,t,mid+j) = u;
            }
        }
        for (int j = 0; j < h; ++j) {
            float y = 0;
            for (int k = 0; k < mid; ++k)
                y += @out1(a,save ? t : 0,k) * float(@in4(e,j,k));
            if (save) @out3(s,t,2*mid+j) = y;
            @out0(t,j) = (s ? @out0(t,j) : 0.f) + @in2(t,s)*y;
        }
    }
}
"""


class _Prefill(jt.Function):
    def execute(self, x, ids, weights, w13, w2):
        n, h = x.shape
        experts, _, mid = w2.shape
        slots = ids.shape[1]
        tiles = (n + 15) // 16 + experts
        save = not jt.flags.no_grad and any(
            v.requires_grad for v in (x, weights, w13, w2))
        # At inference reuse scratch across slots and windows of sorted
        # rows. Training keeps activations in token order for backward.
        capacity = n if save else min(n, 128)
        shapes = [[n, h], [slots if save else 1, capacity, mid],
                  [slots, experts + n + 2 + 2 * tiles],
                  [slots, n, 2 * mid + h] if save else [1, 1, 1]]
        out, act, routes, proj = jt.code(
            shapes, ["float32", "float32", "int32", "float32"],
            [x, ids, weights, w13, w2], cpu_src=_PREFILL_CPU,
            cuda_header=_PREFILL_CUDA_HEADER, cuda_src=_PREFILL_CUDA)
        if save:
            self.x, self.ids, self.weights = x, ids, weights
            self.w13, self.w2 = w13, w2
            self.act, self.routes, self.proj = act, routes, proj
        return out

    def grad(self, dy):
        # Saved matrices are slot-major. The router's own tape handles top-k,
        # renormalization and the score derivative once we return dweights.
        mid = self.w2.shape[2]
        gate, up, expert_out = jt.split(self.proj, [mid, mid, dy.shape[1]], dim=2)
        dweights = (expert_out * dy.unsqueeze(0)).sum(2).transpose(0, 1)
        dy_slot = dy.unsqueeze(0) * self.weights.transpose(0, 1).unsqueeze(2)
        dw2 = _weight_grad(dy_slot, self.act, self.routes, self.w2)
        da = _input_grad(dy_slot, self.w2, self.ids)
        sigmoid = gate.sigmoid()
        dg = da * up * sigmoid * (1 + gate * (1 - sigmoid))
        du = da * (gate * sigmoid)
        dproj = jt.concat([dg, du], dim=2)
        dw13 = _weight_grad(dproj, self.x.unsqueeze(0), self.routes, self.w13)
        dx = _input_grad(dproj, self.w13, self.ids).sum(0)
        return dx.cast(self.x.dtype), None, dweights, dw13, dw2


def _map_grad(shape, dtype, inputs, body):
    """One independent reduction per gradient element on either device."""
    size = "out0_shape0 * out0_shape1 * out0_shape2"
    cpu = f"for (index_t i = 0; i < {size}; ++i) {{ {body} }}"
    cuda = f"""
    __global__ static void moe_grad(@ARGS_DEF) {{
        @PRECALC
        index_t i = (index_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= {size}) return;
        {body}
    }}
    moe_grad<<<({size} + 255) / 256, 256>>>(@ARGS);
    """
    return jt.code(shape, dtype, inputs, cpu_src=cpu, cuda_src=cuda)


def _input_grad(dy, w, ids):
    return _map_grad([dy.shape[0], dy.shape[1], w.shape[2]], "float32",
                     [dy, w, ids], r"""
        int d = i % out0_shape2, t = i / out0_shape2 % out0_shape1;
        int s = i / out0_shape2 / out0_shape1, e = @in2(t,s);
        float sum = 0;
        for (int c = 0; c < in0_shape2; ++c)
            sum += @in0(s,t,c) * float(@in1(e,c,d));
        out0_p[i] = sum;
    """)


def _weight_grad(dy, x, routes, w):
    if not w.requires_grad:
        return None
    # Empty ranges naturally write zero. Accumulate all slots in float32
    # before rounding to the original weight dtype, including repeated ids.
    return _map_grad(w.shape, w.dtype, [dy, x, routes], r"""
        int d = i % out0_shape2, c = i / out0_shape2 % out0_shape1;
        int e = i / out0_shape2 / out0_shape1;
        float sum = 0;
        for (int s = 0; s < in0_shape0; ++s) {
            int a = in1_shape0 == 1 ? 0 : s;
            for (int r = @in2(s,e); r < @in2(s,e+1); ++r) {
                int t = @in2(s,out0_shape0+1+r);
                sum += @in0(s,t,c) * float(@in1(a,t,d));
            }
        }
        out0_p[i] = sum;
    """)


__all__ = ["fused_moe"]
