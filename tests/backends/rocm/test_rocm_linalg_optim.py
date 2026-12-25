"""ROCm rocSOLVER linear algebra and fused optimizer tests."""

import pytest
import jittor as jt

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


# ========================================================================
# test_rocm_solver.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm
from jittor._runtime.dispatch import select_kernel
from jittor.backends.rocm.kernels import linalg as provider



@pytest.mark.parametrize('shape', [(4, 17, 17), (2, 11, 7), (2, 3, 5, 9), (9, 5)])
def test_fp32_rocsolver_reduced_factorization(shape):
    original = np.random.default_rng(4728).normal(size=shape).astype('float32')
    with jt.no_grad():
        x = jt.array(original)
        assert select_kernel('linalg.svd_reduced', x) is not None
        u, s, vh = jt.linalg.svd(x, full_matrices=False)
        jt.sync([u,s,vh]); assert all(t.location() == 'device' for t in (u,s,vh))
        u, s, vh = [t.numpy() for t in (u,s,vh)]
        np.testing.assert_allclose((u*s[...,None,:])@vh, original, atol=1e-5, rtol=2e-5)
        want = np.linalg.svd(original.astype('float64'),compute_uv=False)
        np.testing.assert_allclose(s,want,atol=8e-6,rtol=2e-5)
        eye = np.broadcast_to(np.eye(s.shape[-1]),s.shape[:-1]+(s.shape[-1],s.shape[-1]))
        np.testing.assert_allclose(u.swapaxes(-1,-2)@u, eye, atol=3e-5)
        np.testing.assert_allclose(vh@vh.swapaxes(-1,-2), eye, atol=3e-5)
        np.testing.assert_array_equal(x.numpy(),original)


def test_fp32_rocsolver_strided_rank_deficient_and_small_spectrum():
    rng=np.random.default_rng(44)
    q,_=np.linalg.qr(rng.normal(size=(12,12))); v,_=np.linalg.qr(rng.normal(size=(12,12)))
    values=np.geomspace(1,.000001,12); values[-1]=0
    raw=np.stack([(q*values)@v.T, (v*values)@q.T]).astype('float32')
    with jt.no_grad():
        x=jt.array(raw).transpose(-2,-1)
        u,s,vh=jt.linalg.svd(x);jt.sync([u,s,vh]); assert u.location()==s.location()==vh.location()=='device'
        a=raw.swapaxes(-2,-1)
        np.testing.assert_allclose((u.numpy()*s.numpy()[...,None,:])@vh.numpy(),a,atol=2e-6,rtol=1e-5)
        np.testing.assert_allclose(s.numpy(),np.linalg.svd(a.astype('float64'),compute_uv=False),atol=1.5e-7,rtol=3e-5)
        np.testing.assert_allclose(jt.linalg.svdvals(x).numpy(),s.numpy(),atol=1e-6)


@pytest.mark.parametrize('rhs', [1,4,17])
def test_fp32_rocsolver_device_solve(rhs):
    rng=np.random.default_rng(472)
    raw=rng.normal(size=(2,9,9)).astype('float32')+4*np.eye(9,dtype='float32')
    raw[:,[0,1],:]=raw[:,[1,0],:]
    b=rng.normal(size=(1,rhs,9)).astype('float32')
    with jt.no_grad():
        x=jt.array(raw).transpose(-2,-1); y=jt.array(b).transpose(-2,-1)
        sol=jt.linalg.solve(x,y);sol.sync();assert sol.location()=='device'
        expected=np.linalg.solve(raw.swapaxes(-2,-1).astype('float64'),b.swapaxes(-2,-1))
        np.testing.assert_allclose(sol.numpy(),expected,rtol=2e-5,atol=2e-6)
        np.testing.assert_allclose(raw.swapaxes(-2,-1)@sol.numpy(),np.broadcast_to(b.swapaxes(-2,-1),expected.shape),rtol=2e-5,atol=2e-6)
        np.testing.assert_array_equal(y.numpy(),b.swapaxes(-2,-1))


def test_rocsolver_lu_singular_status_and_exceptional_owner():
    with jt.no_grad():
        a=jt.array([[[1.,2.],[3.,4.]],[[0.,0.],[0.,1.]]]); b=jt.ones((2,2,1))
        with pytest.raises(np.linalg.LinAlgError, match='Singular'):
            jt.linalg.solve(a,b).sync()
        x=jt.array(np.array([[1,np.nan],[2,3]],np.float32))
        assert provider.svd(x) is None  # preserve LAPACK's invalid-input policy
        assert provider.solve(x,jt.ones((2,1))) is None
        assert not provider.supports_svd(x.half())
        with jt.flag_scope(amp_reg=18): assert not provider.supports_svd(x)


def test_rocsolver_linalg_gradients_match_numpy():
    rng=np.random.default_rng(807)
    a=rng.normal(size=(2,6,6)).astype('float32')+6*np.eye(6,dtype='float32')
    b=rng.normal(size=(2,6,3)).astype('float32'); seed=rng.normal(size=b.shape).astype('float32')
    x,y=jt.array(a),jt.array(b)
    da,db=jt.grad((jt.linalg.solve(x,y)*jt.array(seed)).sum(),[x,y]); jt.sync([da,db]);assert da.location()==db.location()=='device'
    db_ref=np.linalg.solve(a.astype('float64').swapaxes(-1,-2),seed)
    x_ref=np.linalg.solve(a.astype('float64'),b)
    np.testing.assert_allclose(db.numpy(),db_ref,rtol=2e-5,atol=1e-6)
    np.testing.assert_allclose(da.numpy(),-db_ref@x_ref.swapaxes(-1,-2),rtol=2e-5,atol=1e-6)
    values=jt.linalg.svdvals(x)
    weights=rng.normal(size=values.shape).astype('float32')
    dx=jt.grad((values*jt.array(weights)).sum(),x); dx.sync();assert dx.location()=='device'
    u,_,vh=np.linalg.svd(a.astype('float64'),full_matrices=False)
    np.testing.assert_allclose(dx.numpy(),(u*weights[...,None,:])@vh,rtol=2e-4,atol=2e-5)


def test_solve_hessian_and_svd_vector_vjp_on_separated_spectrum():
    rng=np.random.default_rng(1028)
    a=np.array([[3.,1.,-.2],[.1,2.,.4],[-.3,.5,.75]],np.float32)
    b=rng.normal(size=(3,2)).astype('float32')
    g=rng.normal(size=b.shape).astype('float32');h=rng.normal(size=a.shape).astype('float32')
    x=jt.array(a); y=jt.array(b)
    loss=(jt.linalg.solve(x,y)*jt.array(g)).sum()
    dx=jt.grad(loss,x); hess=jt.grad((dx*jt.array(h)).sum(),x); hess.sync()
    assert hess.location()=='device'
    def ref(a0):
        sol=np.linalg.solve(a0,b)
        return -np.linalg.solve(a0.T,g)@sol.T
    eps=1e-4
    expected=(ref(a.astype('float64')+eps*h)-ref(a.astype('float64')-eps*h))/(2*eps)
    np.testing.assert_allclose(hess.numpy(),expected,rtol=0.002,atol=2e-4)
    # Different SVD implementations may flip vector signs. Use a projector
    # loss, whose directional derivative is independent of these choices.
    probe=rng.normal(size=3).astype('float32');u,_,vh=jt.linalg.svd(x)
    left=(u[:,0]*jt.array(probe)).sum(); right=(vh[1,:]*jt.array(probe)).sum()
    dx=jt.grad(left*left+right*right,x);dx.sync();assert dx.location()=='device'
    def proj(a0):
        us,_,vs=np.linalg.svd(a0,full_matrices=False)
        return (us[:,0]@probe)**2+(vs[1]@probe)**2
    ad=a.astype('float64')
    expected=(proj(ad+eps*h)-proj(ad-eps*h))/(2*eps)
    np.testing.assert_allclose(np.sum(dx.numpy()*h),expected,rtol=4e-4,atol=5e-5)


# ========================================================================
# test_rocm_solver_workspace.py
# ========================================================================

from unittest import mock

import jittor as jt
import numpy as np
import pytest
from _helpers.rocm import native_rocm
from jittor._runtime.backend_libraries import get_library
from jittor.backends.rocm.kernels import linalg as provider



def test_solver_batch_plan_bounds_local_and_sdk_memory():
    query = get_library('hipblas').rocsolver_batch_chunk
    device = jt.current_device()
    assert query(device,513,513,5,1) == 1
    assert 0 < query(device,513,513,5,255) < 255
    assert query(device,2048,32,0,1) == 1
    assert query(device,16,16,1,1300) == 1300
    # A single packed FP32 coefficient matrix already occupies 256 MiB.
    # Query uses geometry only, without constructing that matrix on device.
    assert query(device,8192,8192,1,1) == 0
    assert query(device,65536,65536,0,1) == 0
    assert query(device,1,1,0,0) == 0


@pytest.mark.parametrize('m,n', [(617,17),(19,621)])
def test_large_rectangular_svd_preserves_factors_and_input(m,n):
    raw=np.random.default_rng(52).normal(size=(3,n,m)).astype(np.float32)
    x=jt.array(raw).transpose(-2,-1)
    with jt.no_grad(), mock.patch('jittor.linalg.decompositions._svd_reduced_forward', side_effect=AssertionError('host factorization')):
        assert provider.supports_svd(x)
        u,s,vh=jt.linalg.svd(x,full_matrices=False)
        assert all(v.sync().location()=='device' for v in (u,s,vh))
        u,s,vh=[v.numpy() for v in (u,s,vh)]
    ref=raw.swapaxes(-1,-2)
    np.testing.assert_allclose((u*s[...,None,:])@vh,ref,atol=5e-5,rtol=2e-5)
    np.testing.assert_allclose(s,np.linalg.svd(ref.astype(np.float64),compute_uv=False),atol=5e-5,rtol=5e-5)
    np.testing.assert_array_equal(x.numpy(),ref)


def test_solve_over_1024_batches_and_gradient():
    rng=np.random.default_rng(82)
    a=rng.normal(size=(1301,5,5)).astype('float32')*.1+np.eye(5,dtype='float32')
    b=rng.normal(size=(1301,5,2)).astype('float32')
    x,y=jt.array(a),jt.array(b)
    with mock.patch('jittor.linalg.solving._solve_forward', side_effect=AssertionError('host factorization')):
        assert provider.supports_solve(x,y)
        sol=jt.linalg.solve(x,y)
        db=jt.grad(sol.sum(),y)
        assert sol.sync().location()==db.sync().location()=='device'
        np.testing.assert_allclose(sol.numpy(),np.linalg.solve(a.astype('float64'),b),atol=2e-6,rtol=2e-5)
        np.testing.assert_allclose(db.numpy(),np.linalg.solve(a.astype('float64').swapaxes(-1,-2),np.ones_like(b)),atol=2e-6,rtol=2e-5)


def test_chunked_solve_tail_status_and_residual():
    # Choose the first count that needs a split on this SDK. Only a bounded
    # amount of input is materialized; RHS values distinguish every batch.
    query=get_library('hipblas').rocsolver_batch_chunk
    size=513
    batches=1
    while batches<255 and query(jt.current_device(),size,size,1,batches)==batches:
        batches=2*batches+1
    chunk=query(jt.current_device(),size,size,1,batches)
    assert 0 < chunk < batches
    if batches%chunk==0:
        batches+=1
    a=np.broadcast_to(np.eye(size,dtype='float32'),(batches,size,size)).copy()
    a*=np.arange(1,batches+1,dtype='float32')[:,None,None]
    b=np.broadcast_to(np.arange(1,batches+1,dtype='float32')[:,None,None],(batches,size,1)).copy()
    with jt.no_grad():
        out=jt.linalg.solve(jt.array(a),jt.array(b)).numpy()
        np.testing.assert_allclose(out,1,rtol=2e-6,atol=2e-6)
        a[-1,0,:]=0
        with pytest.raises(np.linalg.LinAlgError,match='Singular'):
            jt.linalg.solve(jt.array(a),jt.array(b)).sync()


def test_double_and_nonfinite_keep_their_existing_owner():
    m=jt.ones((2,2)).float64()
    assert not provider.supports_svd(m)
    assert not provider.supports_solve(m,m)
    invalid=jt.array([[1.,float('nan')],[0.,1.]])
    assert provider.svd(invalid) is None
    assert provider.solve(invalid,jt.ones((2,1))) is None


# ========================================================================
# test_rocm_fused_sgd.py
# ========================================================================

import numpy as np
import pytest

import jittor as jt
from jittor._runtime.dispatch import select_kernel
from _helpers.rocm import native_rocm



def assert_device_value(value, expected):
    value.sync()
    assert value.location() == "device"
    np.testing.assert_allclose(value.numpy(), expected, rtol=1e-6, atol=5e-7)


@pytest.mark.parametrize("momentum,dampening,nesterov", [(0, .2, False), (.9, .2, False), (.9, 0, True)])
def test_fused_sgd_repeated_updates(momentum, dampening, nesterov):
    rng = np.random.default_rng(46)
    sizes = [16, 17] + [3] * 47
    initial = [rng.normal(size=size).astype("float32") for size in sizes]
    parameters = [jt.array(value) for value in initial]
    velocities = [jt.array(np.full(size, .75, dtype="float32")) for size in sizes]
    reference_velocities = [np.full(size, .75, dtype="float32") for size in sizes]
    rate, decay = .07, .05
    for step in (1, 2, 3):
        gradients_np = [rng.normal(size=size).astype("float32") for size in sizes]
        gradients = [jt.array(g).stop_grad() for g in gradients_np]
        entries = list(zip(parameters, gradients, velocities))
        provider = select_kernel("optim.sgd_fused", [tensor for entry in entries for tensor in entry])
        assert provider is not None
        with jt.no_grad():
            result = provider(entries, rate, momentum, decay, dampening, nesterov, step)
        for i, ((parameter, velocity), grad) in enumerate(zip(result, gradients_np)):
            direction = initial[i] * decay + grad
            if momentum:
                reference_velocities[i] = (direction if step == 1 else
                    momentum * reference_velocities[i] + (1 - dampening) * direction)
                direction = (direction + momentum * reference_velocities[i]
                             if nesterov else reference_velocities[i])
            else:
                assert velocity is velocities[i]
            initial[i] -= rate * direction
            # Read the velocity first. Its returned producer must execute the update.
            assert_device_value(velocity, reference_velocities[i])
            assert_device_value(parameter, initial[i])
            assert parameters[i]._mem_ptr_now == parameter._mem_ptr_now
            np.testing.assert_array_equal(gradients[i].numpy(), grad)
        parameters, velocities = map(list, zip(*result))


@pytest.mark.parametrize('size,offset', [(32768, 0), (1163, 1)])
def test_fp32_adamw_hip_graph_live_metadata(size, offset):
    from jittor.backends.rocm.kernels.optim import _adamw_header

    rng = np.random.default_rng(82)
    with jt.no_grad():
        def make(values):
            return jt.array(np.pad(values, (offset, 0)))[offset:]

        p_ref, m_ref, v_ref, g_ref = [rng.uniform(.1, .8, size).astype('float32') for _ in range(4)]
        p, m, v, g = map(make, (p_ref, m_ref, v_ref, g_ref))
        # Multiple tensors exercise the launch table's block search. The
        # second tensor has fewer blocks and a different partial final block.
        small = [jt.full((117,), .25, dtype='float32') for _ in range(4)]
        header = jt.zeros((9,), dtype='float32')
        jt.sync([p, m, v, g, header, *small], True)

        def update():
            return jt.fused_adamw([p, small[0]], [m, small[1]], [v, small[2]],
                                 [g, small[3]], header, 0., .9, .999, 0., 1e-8)

        # Compile the kernel without changing any tensor. Device capture
        # uses the same pointers but must read metadata afresh on replay.
        guard = np.zeros(9, dtype='float32'); guard[2] = 1
        header._copy_into(jt.array(guard))
        jt.sync(update(), True)
        assert jt.core.graph_capture_begin()
        try:
            outputs = update()
            jt.sync(outputs, False, False)
        finally:
            graph = jt.core.graph_capture_end()
        assert graph, jt.core.graph_capture_refusal()
        try:
            for step in range(1, 5):
                rate = .003 * step
                betas = (.82 + .02 * step, .994 + .001 * step)
                decay, eps = .17, 1e-5
                raw = np.array(_adamw_header(step, rate, betas, decay, eps), dtype='float32')
                if step >= 2:
                    g_ref[:3] = [np.inf, -np.inf, np.nan]
                    g._copy_into(jt.array(g_ref))
                if step == 2:
                    raw[2] = 1  # skip even with a nonfinite gradient
                header._copy_into(jt.array(raw))
                jt.core.graph_launch(graph)
                if raw[2] == 0:
                    with np.errstate(invalid='ignore'):
                        m_ref = raw[3]*m_ref + (np.float32(1)-raw[3])*g_ref
                        v_ref = raw[4]*v_ref + (np.float32(1)-raw[4])*g_ref*g_ref
                        p_ref = p_ref*(np.float32(1)-raw[1]*raw[5]) - raw[7]*m_ref/(np.sqrt(v_ref)/raw[8]+raw[6])
                for alias, value, ref in zip((p, m, v), outputs[::2], (p_ref, m_ref, v_ref)):
                    assert value._storage_address == alias._storage_address
                    assert_device_value(value, ref)
        finally:
            jt.core.graph_release(graph)


def test_fused_sgd_declines_overlapping_operands_and_mixed_dtype():
    p = jt.array(np.ones((8, 8), dtype="float32"))
    g = jt.array(np.zeros((8, 8), dtype="float32"))
    v = jt.array(np.zeros((8, 8), dtype="float32"))
    assert select_kernel("optim.sgd_fused", [p, g, v]) is not None
    same_storage = p.detach()
    assert select_kernel("optim.sgd_fused", [p, same_storage, v]) is None
    assert select_kernel("optim.sgd_fused", [p, g.transpose(0, 1), v]) is None
    assert select_kernel("optim.sgd_fused", [p, g.float16(), v]) is None
    assert select_kernel("optim.sgd_fused", [p, g, v, p, g, v]) is None


def test_rocm_sdpa_math_pos_inf_unmasked_neg_inf_and_additive_mask_semantics():
    from jittor._runtime.backend_libraries import get_library, get_library_ops
    from jittor.backends.rocm.kernels import attention_rows as hip_rows
    from jittor.nn.functional import attention

    ops = get_library_ops("hipblas")
    assert hasattr(ops, "hipblas_sdpa_math")
    assert get_library("hipblas").rocm_triton_causal_arch(-1) == ""

    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0, amp_reg=jt.amp_flags.disabled):
        # 1. Inference SDPA math (small & large row softmax): additive float mask
        # zeroes finite scores when all mask entries are -inf, but preserves NaN
        # when scores contain +inf or NaN; +inf with finite scores yields all-NaN.
        for width in (8, 300):
            q_np = np.ones((1, 1, 4, 2), dtype=np.float32)
            q_np[0, 0, 1, 0] = 1e30  # row 1 col 0 overflows to +inf
            q_np[0, 0, 2, 0] = np.nan  # row 2 has NaN score
            q_np[0, 0, 3, 0] = 1e30  # row 3 col 0 overflows to +inf, other cols finite
            k_np = np.ones((1, 1, width, 2), dtype=np.float32)
            k_np[0, 0, 0, 0] = 1e30
            v_np = np.arange(width * 2, dtype=np.float32).reshape(1, 1, width, 2) + 1.0
            mask_np = np.full((1, 1, 4, width), -np.inf, dtype=np.float32)
            mask_np[0, 0, 3, :] = 0.0
            out = attention.scaled_dot_product_attention(
                jt.array(q_np), jt.array(k_np), jt.array(v_np),
                attn_mask=jt.array(mask_np), scale=1.0)
            out.sync()
            assert out.location() == "device"
            got = out.numpy()
            np.testing.assert_array_equal(got[0, 0, 0], 0.0)
            assert np.isnan(got[0, 0, 1]).all()
            assert np.isnan(got[0, 0, 2]).all()
            assert np.isnan(got[0, 0, 3]).all()

        # 2. Training attention rows (paired <= 256, wide > 512, and wave64 >= 3072):
        # +inf with finite columns -> all-NaN; unmasked all -inf -> all-NaN;
        # causal/boolean all-masked -inf -> 0.0.
        for batch, heads, length in ((2, 4, 128), (1, 1, 520), (24, 2, 128)):
            q_np = np.ones((batch, heads, length, 8), dtype=np.float32)
            k_np = np.ones((batch, heads, length, 8), dtype=np.float32)
            v_np = np.linspace(0.5, 1.5, length * 8, dtype=np.float32).reshape(1, 1, length, 8)
            v_np = np.broadcast_to(v_np, (batch, heads, length, 8)).copy()
            # Row 0 col 0 overflows to +inf while cols 1..length-1 stay finite (8.0).
            q_np[0, 0, 0, 0] = 1e30
            k_np[0, 0, 0, 0] = 1e30
            # Row 1 overflows to -inf on ALL columns.
            q_np[0, 0, 1, :] = -1e30
            k_np[0, 0, :, 1] = 1e30
            q_t, k_t, v_t = jt.array(q_np), jt.array(k_np), jt.array(v_np)
            out_unmasked = hip_rows._compute(q_t, k_t, v_t, None, False)[0]
            out_unmasked.sync()
            o_u = out_unmasked.numpy()
            assert np.isnan(o_u[0, 0, 0]).all()
            assert np.isnan(o_u[0, 0, 1]).all()

            keep_np = np.ones((1, 1, length, length), dtype=bool)
            keep_np[0, 0, 2, :] = False
            out_masked = hip_rows._compute(q_t, k_t, v_t, None, False, mask=jt.array(keep_np))[0]
            out_masked.sync()
            o_m = out_masked.numpy()
            assert np.isnan(o_m[0, 0, 0]).all()
            np.testing.assert_array_equal(o_m[0, 0, 2], 0.0)


def test_rocm_conv_inference_grad_and_miopen_bn_guards():
    from jittor._runtime.backend_libraries import get_library_ops

    ops = get_library_ops("hipblas")
    x = jt.ones((1, 2, 4, 4), dtype="float32")
    w = jt.ones((3, 2, 3, 3), dtype="float32")
    b = jt.zeros((3,), dtype="float32")
    x.start_grad()
    with jt.enable_grad():
        with pytest.raises(RuntimeError, match="no gradients"):
            ops.hipblas_conv_inference(x, w, [b], [1, 1], [1, 1], [1, 1]).sync()

    if hasattr(ops, "miopen_bn_forward"):
        tiny = jt.ones((1, 4, 1, 1), dtype="float32")
        affine = jt.ones((4,), dtype="float32")
        bias = jt.zeros((4,), dtype="float32")
        with pytest.raises(RuntimeError):
            jt.sync(ops.miopen_bn_forward(tiny, affine, bias, 1e-5))
        with pytest.raises(RuntimeError):
            jt.sync(ops.miopen_bn_backward(tiny, affine, tiny, affine, affine, 1e-5))


def test_rocm_unit_lower_triangular_inverse_grad():
    from jittor.backends.rocm.kernels.triangular import unit_lower_triangular_inverse

    rng = np.random.default_rng(83)
    raw = np.tril(rng.normal(scale=0.15, size=(3, 16, 16)).astype(np.float32), -1)
    dy_np = rng.normal(scale=0.5, size=(3, 16, 16)).astype(np.float32)
    a = jt.array(raw).start_grad()
    y = unit_lower_triangular_inverse(a)
    da = jt.grad((y * jt.array(dy_np)).sum(), a)
    jt.sync([y, da], True)
    assert y.location() == da.location() == 'device'

    eye = np.broadcast_to(np.eye(16, dtype=np.float32), raw.shape)
    y_ref = np.linalg.inv(eye - raw)
    da_ref = np.tril(np.matmul(np.matmul(np.swapaxes(y_ref, -1, -2), dy_np), np.swapaxes(y_ref, -1, -2)), -1)
    np.testing.assert_allclose(y.numpy(), y_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(da.numpy(), da_ref, rtol=1e-4, atol=1e-4)
