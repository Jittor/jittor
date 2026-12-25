"""FP16 inference specialization for one rotary GQA layer and cached token."""
from functools import lru_cache
from pathlib import Path


_SHAPES = ((896,), (896, 896), (896,), (128, 896), (128,), (128, 896),
           (128,), (896, 896), (896,), (4864, 896), (4864, 896), (896, 4864))


@lru_cache(maxsize=1)
def _header():
    return Path(__file__).with_suffix(".cuh").read_text(encoding="utf8")


_SOURCE = r"""

    using namespace jt_cached_gqa_896;
    CHECK(in5->num == 896 && in6->num == 896 * 896 && in7->num == 896);
    CHECK(in8->num == 128 * 896 && in9->num == 128);
    CHECK(in10->num == 128 * 896 && in11->num == 128);
    CHECK(in12->num == 896 * 896 && in13->num == 896);
    CHECK(in14->num == 4864 * 896 && in15->num == 4864 * 896 && in16->num == 896 * 4864);
    int n=in3_shape2+1;
    CHECK(n>=2 && n<=1280 && in4_shape2==in3_shape2);
    auto st=cudaStreamPerThread;
    H *tmp=(H*)out3_p, *norm=tmp, *qkvbuf=tmp+896, *q=tmp+2048, *score=tmp+2944;
    H *att=tmp+20864, *proj=tmp+21760, *res=tmp+22656, *gate=tmp+23552;
    jt_cached_gqa_896::rms<<<1,896,0,st>>>((const H*)in0_p,nullptr,(const H*)in5_p,norm,nullptr);
    jt_cached_gqa_896::qkv<<<288,128,0,st>>>(norm,(const H*)in6_p,(const H*)in7_p,(const H*)in8_p,
         (const H*)in9_p,(const H*)in10_p,(const H*)in11_p,qkvbuf);
    int grid=(((n-1)*128>1024?(n-1)*128:1024)+255)/256;
    jt_cached_gqa_896::append<<<grid,256,0,st>>>((const H*)in3_p,(const H*)in4_p,(H*)out1_p,(H*)out2_p,
                          qkvbuf,(const H*)in1_p,(const H*)in2_p,q,n);
    jt_cached_gqa_896::qk<<<dim3((n+3)/4,14),128,0,st>>>(q,(const H*)out1_p,score,n);
    jt_cached_gqa_896::probability<<<14,256,0,st>>>(score,n);
    jt_cached_gqa_896::attention<<<dim3(4,14),512,0,st>>>(score,(const H*)out2_p,att,n);
    jt_cached_gqa_896::linear<896><<<224,128,0,st>>>(att,(const H*)in12_p,nullptr,proj);
    jt_cached_gqa_896::rms<<<1,896,0,st>>>(proj,(const H*)in0_p,(const H*)in13_p,norm,res);
    jt_cached_gqa_896::mlp<<<1216,128,0,st>>>(norm,(const H*)in14_p,(const H*)in15_p,gate);
    jt_cached_gqa_896::linear<4864><<<224,128,0,st>>>(gate,(const H*)in16_p,res,(H*)out0_p);
    CHECK(cudaGetLastError()==cudaSuccess);
"""


def _require(value, shape):
    from jittor._core.dtypes import dtype_name
    device = value.device
    backend = device.partition(":")[0] if isinstance(device, str) else device.type
    if (tuple(value.shape) != shape or dtype_name(value.dtype) != "float16"
            or backend != "cuda" or not value._storage_is_contiguous()):
        raise ValueError("expected contiguous CUDA FP16 tensor of shape " + str(shape))


class CachedGQA896:
    """Fixed layer of 14 Q heads, 2 KV heads, dimension 64 and SiLU MLP.

    Inputs and weights must be immutable during a decode. The returned cache
    owns its storage, including every previously cached position.
    """

    def __init__(self, weights):
        self.weights = tuple(weights)
        if len(self.weights) != len(_SHAPES):
            raise ValueError("expected twelve projection, bias and norm tensors")
        for value, shape in zip(self.weights, _SHAPES):
            _require(value, shape)

    def __call__(self, x, cos, sin, keys, values):
        import jittor as jt

        from jittor._core.flags import _output_requires_grad
        if _output_requires_grad(x, cos, sin, keys, values, self.weights):
            raise RuntimeError("cached GQA only supports inference")
        _require(x, (1, 1, 896))
        _require(cos, (1, 1, 64))
        _require(sin, (1, 1, 64))
        n = int(keys.shape[2])
        if not 0 < n < 1280:
            raise ValueError("cached length must be in [1, 1279]")
        _require(keys, (1, 2, n, 64))
        _require(values, (1, 2, n, 64))
        shape = (1, 2, n + 1, 64)
        # Workspace ends at the 4864-element gated projection (offset 23552).
        y, new_k, new_v, _ = jt.code(
            [(1, 1, 896), shape, shape, (28416,)], ["float16"] * 4,
            [x, cos, sin, keys, values, *self.weights],
            cuda_header=_header(), cuda_src=_SOURCE)
        return y, new_k, new_v
