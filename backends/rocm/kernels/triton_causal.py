"""Optional compile-only HCU Triton provider for FP16/BF16 fused inference.

Only Torch's admitted fused/reduced-precision policy selects this kernel.
The strict FP32 math backend, gradients and unsupported geometries remain
with the canonical attention implementation. Triton supplies HSACO only;
the native Jittor op owns device buffers, stream and HIP launch.
"""
from functools import lru_cache
import fcntl
import hashlib
import importlib
import importlib.util
import json
import math
import os
import re
from pathlib import Path
import sys
import tempfile
import warnings

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.amp_context import torch_autocast_active
from jittor._runtime.backend_libraries import get_library, get_library_ops
from jittor._runtime import step_capture
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs


# Below the crossover the composite/SDK route avoids Triton launch overhead.
# L and D are runtime arguments. The compiled online tile pads D for tl.dot.
_MIN_LENGTH = 512
_MAX_LENGTH = 32768
_MAX_DIM = 128
_MAX_HSACO_BYTES = 32 << 20
_ABI = 'hcu-triton-3.8-module-two-null-scratch-v9-token-output'
# Keep the training/shared legacy cache ABI unchanged; the new compiler
# attributes/options already distinguish the aligned inference artifacts.
_compiler = None
_compiler_warnings = set()


def _warn_once(message):
    if message not in _compiler_warnings:
        _compiler_warnings.add(message)
        warnings.warn(message, RuntimeWarning, stacklevel=3)


def _compiler_state():
    """Discover an optional *real* vendor compile-only HCU backend.

    The installed vendor 3.8 driver appends two scratch pointers to the
    explicit kernel parameters. Decline unknown launch ABIs rather than
    guessing from an importable module or a CUDA-namespace alias.
    """
    global _compiler
    if _compiler is not None:
        return _compiler
    current = sys.modules.get('triton')
    if current is not None and (getattr(current, '__triton_shim__', False)
            or getattr(current, '__jittor_triton_shim__', False)):
        return None
    if current is None and importlib.util.find_spec('triton') is None:
        return None
    try:
        import triton
        if (getattr(triton, '__triton_shim__', False)
                or getattr(triton, '__jittor_triton_shim__', False)
                or getattr(triton, '__version__', '').split('+')[0] != '3.8.0'):
            return None
        # No runtime driver initialization: inspect the compiler and the ABI
        # declaration as source, then use a fully explicit compiler target.
        try:
            hcu = importlib.import_module('triton.backends.hcu.compiler')
        except ModuleNotFoundError as error:
            if error.name == 'triton.backends.hcu' or error.name == 'triton.backends.hcu.compiler':
                return None
            raise
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
        from triton.compiler.compiler import make_backend, get_cache_invalidating_env_vars
        from triton.runtime.cache import get_cache_key
        from triton.runtime.errors import HSACOError
        from .triton_causal_kernel import fused_attention
    except ImportError as error:
        _warn_once('Optional HCU Triton attention compiler cannot be imported: ' + str(error))
        return None
    driver = Path(hcu.__file__).with_name('driver.py')
    if not driver.is_file():
        return None
    source = driver.read_text(encoding='utf-8')
    global_arg = 'params.append("&global_scratch")'
    profile_arg = 'params.append("&profile_scratch")'
    if global_arg not in source or profile_arg not in source or source.index(global_arg) > source.index(profile_arg):
        return None
    target = GPUTarget('hcu', 'gfx928', 64)
    if not hcu.HIPBackend.supports_target(target):
        return None
    backend = make_backend(target)
    if not isinstance(backend, hcu.HIPBackend) or backend.binary_ext != 'hsaco':
        return None
    _compiler = (triton, target, backend, ASTSource, get_cache_invalidating_env_vars,
                 get_cache_key, HSACOError, fused_attention)
    return _compiler


@lru_cache(maxsize=32)
def _device_arch(device):
    module = get_library('hipblas')
    fn = getattr(module, 'rocm_triton_causal_arch', None)
    if fn is None:
        return ''
    return fn(device)


def _geometry(query, key, value, attn_mask, dropout_p, is_causal, scale,
              allow_reduced_precision, enable_gqa):
    if ((not jt.flags.no_grad and _output_requires_grad(query, key, value))
            or not jt.flags.use_cuda or (jt.flags.amp_reg and not torch_autocast_active())
            or attn_mask is not None or dropout_p != 0
            or allow_reduced_precision is not True
            or jt.core.graph_capture_active()
            or not all(isinstance(t, jt.Var) and t.ndim == 4
                       and t.dtype == query.dtype for t in (query, key, value))
            or dtype_name(query.dtype) not in ('float16', 'bfloat16')):
        return None
    b, h, length, dim = tuple(query.shape)
    bk, hk, lk, dk = tuple(key.shape)
    rectangular = length != lk
    # Start with compact, unmasked K/V and vectorizable channels. Causal
    # rectangles retain the existing top-left/bottom-right dispatch rules.
    if rectangular and (is_causal or not 64 <= lk <= 512 or lk * 2 > length
                        or dim < 32 or dim % 8):
        return None
    short = (not rectangular and not is_causal and h == hk and 64 <= length <= 256
             and 16 <= dim <= 64 and dim & (dim - 1) == 0
             and query.numel() >= 1 << 16)
    if (tuple(value.shape) != tuple(key.shape) or (b, dim) != (bk, dk)
            or min(b,h,hk) <= 0 or h % hk or bool(enable_gqa) != (h != hk)
            or (not short and not _MIN_LENGTH <= length <= _MAX_LENGTH)
            or not 1 <= dim <= _MAX_DIM
            or b*h > 65535 or max(query.numel(), key.numel()) > 2147483647):
        return None
    # Native HCU selects mathematical SDPA when the channel stride is not
    # one. Its causal nonfinite propagation differs from the fused tile's.
    if any(t._storage_strides()[-1] != 1 for t in (query, key, value)):
        return None
    if short:
        # The short module uses signed 32-bit offsets relative to the live
        # logical first element. Guard the physical span, not just numel.
        for t in (query, key, value):
            strides = t._storage_strides()
            if (any(s < 0 or s > 2147483647 for s in strides)
                    or sum((d - 1) * s for d, s in zip(t.shape, strides)) > 2147483647):
                return None
    # The public caller may explicitly supply the mathematical default;
    # accept only that exact finite value, not arbitrary attention scales.
    if scale is not None:
        # Python callers compute D**-0.5 or 1/sqrt(D). These can differ by
        # one FP64 ULP, but the actual kernel scale has FP32 precision.
        default_scale = 1./math.sqrt(dim)
        if (type(scale) not in (float,int)
                or not default_scale-1e-12 <= scale <= default_scale+1e-12):
            return None
    group = h//hk
    backend, device = jt.core.dispatch_context([query, key, value])
    if backend != 'rocm' or device < 0 or _device_arch(device) != 'gfx928':
        return None
    if not hasattr(get_library_ops('hipblas'), 'hipblas_triton_causal'):
        return None
    return length, lk, dim, h, group, bool(is_causal), short


def supported(query, key, value, *, attn_mask=None, dropout_p=0.0,
              is_causal=False, scale=None, allow_reduced_precision=False,
              enable_gqa=False):
    return (_geometry(query, key, value, attn_mask, dropout_p, is_causal, scale,
                      allow_reduced_precision, enable_gqa) is not None
            and _compiler_state() is not None)


def _atomic_write(path, data):
    # Same-directory rename publishes the complete binary/metadata, never a
    # half-written HSACO. The metadata is published last under build.lock.
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name+'.', delete=False) as f:
            tmp = Path(f.name)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        tmp = None
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink()


def _metadata_tuple(directory, data, digest, dim_tile, dtype, visit, causal, bm, bn, warps=4):
    if not isinstance(data, dict):
        raise ValueError('metadata must be an object')
    if (data.get('abi') != _ABI or data.get('key') != digest or data.get('arch') != 'gfx928'
            or data.get('dim_tile') != dim_tile or data.get('dtype') != dtype or data.get('visit') != visit
            or data.get('causal') is not causal
            or data.get('bm') != bm or data.get('bn') != bn or data.get('warps') != warps):
        raise ValueError('cache metadata does not match the compiled geometry/ABI')
    name = data.get('kernel_name')
    size = data.get('hsaco_size')
    shared = data.get('shared')
    sha = data.get('hsaco_sha256')
    if (not isinstance(name, str) or not 0 < len(name) <= 512 or '\0' in name
            or type(size) is not int or not 0 < size <= _MAX_HSACO_BYTES
            or type(shared) is not int or not 0 <= shared <= (1 << 20)
            or not isinstance(sha, str) or len(sha) != 64
            or any(c not in '0123456789abcdef' for c in sha)):
        raise ValueError('invalid kernel metadata')
    binary = directory/('kernel-' + sha + '.hsaco')
    if not binary.is_file() or binary.stat().st_size != size:
        raise ValueError('missing or truncated HSACO cache payload')
    if hashlib.sha256(binary.read_bytes()).hexdigest() != sha:
        raise ValueError('HSACO cache content hash mismatch')
    return str(binary.resolve()), name, bm, warps, shared


@lru_cache(maxsize=32)
def _resolved_cache_root(path, identity):
    return str(Path(path).resolve())


def _cache_root(path):
    """Avoid walking every path component before an already-loaded launch.

    Keep the live flag, relative cwd and directory identity in the lookup.
    Re-resolve if a symlink has changed destinations or the resolved directory
    has been moved. Missing roots still use the normal resolution/creation
    path, rather than publishing a stale identity for a nonexistent path.
    """
    path = os.fspath(path)
    if not os.path.isabs(path):
        # Do not lexically collapse '..': after a symlink it follows the
        # target's physical parent, as Path.resolve() did originally.
        path = os.path.join(os.getcwd(), path)
    try:
        info = os.stat(path)
    except OSError:
        return str(Path(path).resolve())
    identity = (info.st_dev, info.st_ino)
    resolved = _resolved_cache_root(path, identity)
    if resolved != path:
        try:
            target = os.stat(resolved)
        except OSError:
            target = None
        if target is None or (target.st_dev, target.st_ino) != identity:
            _resolved_cache_root.cache_clear()
            resolved = _resolved_cache_root(path, identity)
    return resolved


@lru_cache(maxsize=64)
def _artifact(dim_tile, dtype, visit, causal, aligned_length, exact_dim, static_dim, static_group,
              cache_root, short_tile=0, token_heads=0, token_output=False, key_length=0,
              aligned_buffers=False, wide_tile=False):
    # The in-process memo hits after one compile/validated cache read; the
    # content-keyed disk cache includes Triton's own source/toolchain/options
    # identity and invalidating environment variables.
    if token_output and (not token_heads or short_tile or causal):
        return None
    state = _compiler_state()
    if state is None:
        return None
    triton, target, backend, ASTSource, env_vars, cache_key, HSACOError, kernel_fn = state
    if aligned_buffers and (short_tile or not exact_dim or dim_tile != 128 or not aligned_length):
        return None
    if wide_tile and (not aligned_buffers or causal or aligned_length < 1024):
        return None
    bm = 128 if wide_tile else (32 if short_tile else 64)
    warps = 8 if wide_tile else 4
    # A padded 128-wide tile carries the large output accumulator plus
    # dimension masks. Halving BN reduces the live VGPR footprint there.
    # At exact width, K/V reuse wins even with the causal mask. BN still
    # divides VISIT, so masked nonfinite V in the last logical tile is
    # visited in the same way when the physical tile is narrowed.
    narrow_k = key_length or (dim_tile == 128 and not exact_dim)
    bn = short_tile or (32 if narrow_k else 64)
    signature = {name: '*bf16' if dtype == 'bfloat16' else '*fp16' for name in ('Q','K','V','O')}
    if short_tile:
        from .triton_causal_kernel import fused_short_attention as kernel_fn
        constants = dict(D=dim_tile, BM=bm, BN=bn, BD=dim_tile,
                         SCALE=math.log2(math.e)/math.sqrt(dim_tile))
        signature.update({name: 'i32' for name in ('L','H','QBS','QHS','QLS',
            'KBS','KHS','KLS','VBS','VHS','VLS')})
    else:
        constants = dict(BD=dim_tile, BM=bm, BN=bn, VISIT=visit, CAUSAL=causal,
                         ALIGNED_LENGTH=aligned_length, EXACT_DIM=exact_dim,
                         STATIC_GROUP=static_group, STATIC_DIM=static_dim, TOKEN_HEADS=token_heads,
                         TOKEN_OUTPUT=token_output, KEY_LENGTH=key_length,
                         STATIC_SCALE=math.log2(math.e)/math.sqrt(static_dim or dim_tile) if (exact_dim or static_dim) else 0.)
        signature.update(length='i32', dim='i32', group='i32', log2_scale='fp32')
    signature.update({name: 'constexpr' for name in constants})
    # A dense/packed narrow tensor whose byte span fits signed int32 can
    # use HCU buffer addressing. Native launch enforces 16-byte alignment
    # even for offset/foreign storage. These attributes reduce address VGPRs
    # and SGPR spills; they are part of the compiler cache identity.
    attrs = ({(i,): [['tt.divisibility', 16], ['tt.pointer_range', 32]]
              for i in range(4)} if aligned_buffers else None)
    source = ASTSource(kernel_fn, signature, constexprs=constants, attrs=attrs)
    options = dict(num_warps=warps, num_stages=1, waves_per_eu=1)
    if wide_tile and not key_length:
        options['kpack'] = 2
    try:
        identity = cache_key(source, backend, backend.parse_options(dict(options)), env_vars())
    except OSError as error:
        _warn_once('Optional HCU causal attention toolchain unavailable: ' + str(error))
        return None
    digest = hashlib.sha256((_ABI + ':' + identity).encode()).hexdigest()
    directory = Path(cache_root)/'rocm_triton_causal'/digest
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory/'kernel.json'
    with (directory/'build.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if manifest.is_file():
            try:
                return _metadata_tuple(directory, json.loads(manifest.read_text(encoding='utf-8')),
                                       digest, dim_tile, dtype, visit, causal, bm, bn, warps)
            except (ValueError, OSError) as error:
                _warn_once('Rebuilding invalid HCU attention cache: ' + str(error))
        try:
            kernel = triton.compile(source, target=target, options=options)
        except (triton.CompilationError, HSACOError, triton.OutOfResources) as error:
            # A compiler can legitimately reject an admitted tile on another
            # vendor build. Publish neither a broken kernel nor fake fastpath.
            _warn_once('Optional HCU causal attention compilation declined: ' + str(error))
            return None
        meta = kernel.metadata
        if (meta.target.arch != 'gfx928' or int(meta.target.warp_size) != 64
                or int(meta.num_warps) != warps or int(getattr(meta,'num_ctas',1)) != 1
                or bool(getattr(meta,'launch_cooperative_grid',False))
                or int(getattr(meta,'global_scratch_size',0)) != 0
                or int(getattr(meta,'profile_scratch_size',0)) != 0
                or bool(getattr(meta,'use_rocshmem',False))
                or bool(getattr(meta,'tensordesc_meta',[]))):
            _warn_once('Optional HCU causal attention kernel requires an unsupported launch ABI')
            return None
        if aligned_buffers:
            # Only admit the new variants when compiler assembly metadata
            # confirms the requested launch bounds and zero VGPR/scratch spills
            # (DTK 26.10 aillvm may spill SGPRs into VGPRs with zero scratch).
            assembly = kernel.asm.get('amdgcn', '')
            for field, expected in (('private_segment_fixed_size', 0),
                                    ('vgpr_spill_count', 0),
                                    ('max_flat_workgroup_size', warps * 64)):
                if re.findall(r'^\s*\.' + field + r':\s*(\d+)\s*$', assembly, re.M) != [str(expected)]:
                    _warn_once('Optional HCU wide attention kernel declined: ' + field)
                    return None
        if not 0 <= int(meta.shared) <= 65536:
            _warn_once('Optional HCU attention kernel exceeds LDS capacity')
            return None
        code = bytes(kernel.asm['hsaco'])
        sha = hashlib.sha256(code).hexdigest()
        if not 0 < len(code) <= _MAX_HSACO_BYTES:
            raise RuntimeError('unexpected HCU causal attention HSACO size')
        binary = directory/('kernel-' + sha + '.hsaco')
        payload = dict(abi=_ABI,key=digest,arch='gfx928',dim_tile=dim_tile,dtype=dtype,
                       visit=visit,causal=causal,bm=bm,bn=bn,warps=warps,kernel_name=kernel.name,
                       hsaco_size=len(code),hsaco_sha256=sha,shared=int(meta.shared))
        _atomic_write(binary,code)
        _atomic_write(manifest,(json.dumps(payload,sort_keys=True)+'\n').encode())
        return _metadata_tuple(directory,payload,digest,dim_tile,dtype,visit,causal,bm,bn,warps)


def inference(query, key, value, *, attn_mask=None, dropout_p=0.0,
              is_causal=False, scale=None, allow_reduced_precision=False,
              enable_gqa=False):
    # Cached Torch SDPA routes may call a provider directly. Re-check all
    # compatibility boundaries before launch, not merely at registry select.
    geometry = _geometry(query,key,value,attn_mask,dropout_p,is_causal,scale,
                         allow_reduced_precision,enable_gqa)
    if geometry is None or _compiler_state() is None:
        return None
    length,key_length,dim,heads,group,causal,short=geometry
    if short:
        artifact = _artifact(dim, dtype_name(query.dtype), 0, False, 0, True, 0, 0,
                             _cache_root(jt.flags.cache_path), 1 << (length-1).bit_length())
        if artifact is None:
            return None
        path,name,bm,warps,shared=artifact
        # Direct consumption of a pending aliased projection keeps the
        # captured step smaller. In ordinary eager execution the explicit
        # storage copies also serve as submission boundaries: dropping them
        # delays the next device work and loses CPU/device overlap.
        operands = (query,key,value) if (step_capture.tracing() or step_capture.active()) else tuple(
            t if t._storage_is_contiguous() else t.contiguous() for t in (query,key,value))
        with jt.no_grad():
            result = get_library_ops('hipblas').hipblas_triton_causal(
                *operands,path,name,length,heads,group,bm,warps,shared,False,True)
        return _stop_grad_outputs(result.permute(0,2,1,3))
    # gfx928 groups head widths into four 32-channel bands for its fused
    # causal traversal. A masked 0*Inf in a visited V tile is observable.
    visit = (64,256,64,128)[(dim - 1)//32] if causal else 64
    dim_tile = max(16, 1 << (dim-1).bit_length())
    exact_dim = dim == dim_tile
    # A non-power-of-two head still has aligned vectorizable row addresses
    # when the row stride is a multiple of eight narrow elements.  On HCU
    # the dynamic dimension in these fully tiled noncausal kernels otherwise
    # creates substantial scalar register spills in the address arithmetic.
    # Preserve the original tile/accumulation order, runtime tail path and
    # causal traversal; specialize only the aligned, wider noncausal rows.
    static_dim = dim if (not causal and not exact_dim and dim_tile >= 64
                         and dim % 8 == 0 and length % 64 == 0) else 0
    aligned_length = length if (exact_dim or static_dim) and length % 64 == 0 else 0
    inputs = (query, key, value)
    token_heads = 0
    if not causal and group == 1 and heads > 1 and dim % 8 == 0:
        row_stride = heads * dim
        if all(tuple(t._storage_strides()) == (t.shape[2] * row_stride, dim, row_stride, 1)
               and t._storage_offset() == 0 for t in inputs):
            token_heads = heads
    # A packed token-major result preserves the usual Torch fused-attention
    # layout, so a following transpose/reshape into projection rows can stay
    # a view. Keep the original dense output for all other admitted layouts.
    token_output = bool(token_heads)
    args = (dim_tile, dtype_name(query.dtype), visit, causal,
            aligned_length, exact_dim, static_dim, group if aligned_length else 0,
            _cache_root(jt.flags.cache_path))
    layout = dict(token_heads=token_heads, token_output=token_output,
                  key_length=key_length if key_length != length else 0)
    # Preserve the causal visit granularity and use a larger noncausal
    # query tile only when there are enough independent workgroups to
    # occupy gfx928's 120 CUs. Keep the smaller tile for thin grids.
    wide_tile = (not causal and length >= 1024
                 and query.shape[0] * heads * ((length + 127) // 128) >= 480)
    # Include masked tile tails in the signed byte-offset bound.
    padded_q = query.shape[0] * heads * ((length + 127) // 128 * 128) * dim
    padded_k = key.shape[0] * key.shape[1] * ((key_length + 63) // 64 * 64) * dim
    # Buffer addressing also reduces SGPR pressure for the smaller aligned
    # query grids. Only the BM128 variant needs the longer-sequence cutoff.
    # Extend the existing route to medium square attention. Keep known
    # misaligned views on the old route to avoid alignment-copy overhead.
    aligned_buffers = (dim == 128 and aligned_length
                       and max(padded_q, padded_k) <= (1 << 30) - 1
                       and (length >= 1024 or (key_length == length
                            and all(t._storage_offset() % 8 == 0 for t in inputs))))
    artifact = None
    if aligned_buffers:
        artifact = _artifact(*args, **layout, aligned_buffers=True, wide_tile=wide_tile)
    if artifact is None:
        aligned_buffers = False
        artifact = _artifact(*args, **layout)
    if artifact is None:
        return None
    path,name,bm,warps,shared=artifact
    if not token_heads:
        inputs = tuple(t if t._storage_is_contiguous() else t.contiguous() for t in inputs)
    with jt.no_grad():
        result = get_library_ops('hipblas').hipblas_triton_causal(
            *inputs,path,name,length,heads,group,bm,warps,shared,causal,False,
            bool(token_heads),token_output,key_length if key_length != length else 0,
            bool(aligned_buffers))
    return _stop_grad_outputs(result.permute(0,2,1,3) if token_output else result)


def supported_gqa(query, key, value, enable_gqa=True, **kwargs):
    # The GQA domain receives compact K/V even for detected repeat views;
    # explicit enable_gqa lives at the public dispatcher, not in this call.
    return supported(query, key, value, enable_gqa=True, **kwargs)


def inference_gqa(query, key, value, enable_gqa=True, **kwargs):
    return inference(query, key, value, enable_gqa=True, **kwargs)


def fused_supported(q, k, v, **kwargs):
    if jt.flags.no_grad or not _output_requires_grad(q, k, v):
        return supported(q, k, v, **kwargs)
    from .triton_flash_training import supported as training_supported
    return training_supported(q, k, v, **kwargs)


def fused(q, k, v, **kwargs):
    if jt.flags.no_grad or not _output_requires_grad(q, k, v):
        return inference(q, k, v, **kwargs)
    from .triton_flash_training import training
    return training(q, k, v, **kwargs)


def fused_supported_gqa(q, k, v, enable_gqa=True, **kwargs):
    if jt.flags.no_grad or not _output_requires_grad(q, k, v):
        return supported_gqa(q, k, v, **kwargs)
    from .triton_flash_training import supported_gqa as training_supported
    return training_supported(q, k, v, **kwargs)


def fused_gqa(q, k, v, enable_gqa=True, **kwargs):
    if jt.flags.no_grad or not _output_requires_grad(q, k, v):
        return inference_gqa(q, k, v, **kwargs)
    from .triton_flash_training import training_gqa
    return training_gqa(q, k, v, **kwargs)
