"""Chunked fused Linear + Cross-Entropy for large-vocabulary ACL training."""

from numbers import Integral
import jittor as jt
from .cross_entropy_loss_op import CrossEntropyLossACL


def _validate_chunk_size(chunk_size):
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, Integral) or int(chunk_size) <= 0:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")
    return int(chunk_size)

_CE_ACL = None


def _get_ce_acl():
    global _CE_ACL
    if _CE_ACL is None:
        _CE_ACL = CrossEntropyLossACL()
    return _CE_ACL


def _matmul_chunk(hc, w, trans_b):
    return jt.matmul(hc, w.transpose(0, 1)) if trans_b else jt.matmul(hc, w)


def _matmul_dh(dlogits_c, w, trans_b):
    return jt.matmul(dlogits_c, w) if trans_b else jt.matmul(dlogits_c, w.transpose(0, 1))


def _matmul_dw(dlogits_c, hc, trans_b):
    return jt.matmul(dlogits_c.transpose(0, 1), hc) if trans_b else jt.matmul(hc.transpose(0, 1), dlogits_c)


class _FusedChunkedLinearCEReduced(jt.Function):
    """Single-pass chunked Linear + CE for scalar reduction (mean / sum)."""

    def execute(self, h, weight, target, trans_b=True, ignore_index=-100,
                reduction="mean", chunk_size=1024):
        N = int(h.shape[0])
        V = int(weight.shape[0]) if trans_b else int(weight.shape[1])
        h_dt = str(h.dtype)
        need_grad = not bool(getattr(jt.flags, "no_grad", 0))
        self.h_req = need_grad and bool(h.requires_grad)
        self.w_req = need_grad and bool(weight.requires_grad)
        self.h_dt = h_dt

        ce_op = _get_ce_acl()
        with jt.no_grad():
            valid_all = jt.logical_and(target >= 0, target < V)
            if ignore_index is not None:
                valid_all = jt.logical_and(valid_all, target != ignore_index)
            if reduction == "mean":
                total_valid = jt.ops.reduce(valid_all.float32(), "add", (0,), False)
                inv_denom = 1.0 / jt.maximum(total_valid, jt.array(1.0, dtype="float32"))
            else:
                inv_denom = None

            total_loss = None
            dh_chunks = [] if self.h_req else None
            dW_acc = None
            h_det = h.detach()
            w_det = weight.detach()
            if not h_det.is_finished:
                jt.sync([h_det], False)

            for start in range(0, N, chunk_size):
                end = min(start + chunk_size, N)
                hc = h_det[start:end]
                tc = target[start:end]
                vc = valid_all[start:end]
                safe_tc = (tc * vc.cast(tc.dtype)).cast("int64")
                wc_mask = vc.float32()

                if self.h_req or self.w_req:
                    with jt.enable_grad():
                        logits_c = _matmul_chunk(hc, w_det, trans_b)
                        logits_f32 = logits_c.float32() if h_dt != "float32" else logits_c
                        logits_f32 = logits_f32.detach()
                        logits_f32.start_grad()
                        raw_loss_c = ce_op(logits_f32, safe_tc)
                        loss_c = jt.ops.reduce(raw_loss_c * wc_mask, "add", (0,), False)
                        if inv_denom is not None:
                            loss_c = loss_c * inv_denom
                        dlogits_f32 = jt.grad(loss_c, logits_f32)
                    lc_det = loss_c.detach()
                    total_loss = lc_det if total_loss is None else (total_loss + lc_det)
                    # For float16, keep dlogits/dh/dW accumulation in float32 until
                    # grad(grad_loss) applies dynamic loss scaling, preventing FP16
                    # underflow on small normalized gradients (e.g. 2^-28 * 65536).
                    keep_f32_grad = (h_dt == "float16")
                    dlogits_c = (
                        dlogits_f32.detach()
                        if (h_dt == "float32" or keep_f32_grad)
                        else dlogits_f32.detach().cast(h_dt)
                    )
                    w_grad_in = w_det.float32() if keep_f32_grad else w_det
                    h_grad_in = hc.float32() if keep_f32_grad else hc
                    to_sync = [total_loss]
                    if self.h_req:
                        dh_c = _matmul_dh(dlogits_c, w_grad_in, trans_b)
                        dh_chunks.append(dh_c)
                        to_sync.append(dh_c)
                    if self.w_req:
                        dw_c = _matmul_dw(dlogits_c, h_grad_in, trans_b)
                        dW_acc = dw_c if dW_acc is None else (dW_acc + dw_c)
                        to_sync.append(dW_acc)
                    jt.sync(to_sync, False)
                else:
                    logits_c = _matmul_chunk(hc, w_det, trans_b)
                    logits_f32 = logits_c.float32() if h_dt != "float32" else logits_c
                    raw_loss_c = ce_op(logits_f32, safe_tc)
                    loss_c = jt.ops.reduce(raw_loss_c * wc_mask, "add", (0,), False)
                    if inv_denom is not None:
                        loss_c = loss_c * inv_denom
                    total_loss = loss_c if total_loss is None else (total_loss + loss_c)
                    jt.sync([total_loss], False)

            if reduction == "mean":
                total_loss = jt.where(
                    total_valid > 0,
                    total_loss,
                    jt.array(float("nan"), dtype="float32"),
                )
            self.saved_dh = jt.concat(dh_chunks, dim=0) if self.h_req else None
            self.saved_dW = dW_acc if self.w_req else None
        return total_loss.start_grad() if (self.h_req or self.w_req) else total_loss

    def grad(self, grad_loss):
        # Multiply in FP32 so FP16 dynamic loss scaling (e.g. 65536) never overflows
        # before scaling small gradients; keep saved_dh/saved_dW for retain_graph=True.
        scale = grad_loss.float32().detach()
        dh = None
        dW = None
        out_dt = self.h_dt
        if self.h_req and self.saved_dh is not None:
            dh = (self.saved_dh.float32() * scale).cast(out_dt)
            dh._set_first_order_only()
        if self.w_req and self.saved_dW is not None:
            dW = (self.saved_dW.float32() * scale).cast(out_dt)
            dW._set_first_order_only()
        return dh, dW, None


class _FusedChunkedLinearCENone(jt.Function):
    """Chunked Linear + CE for per-token reduction='none' (ms-swift)."""

    def execute(self, h, weight, target, trans_b=True, ignore_index=-100,
                chunk_size=1024):
        N = int(h.shape[0])
        V = int(weight.shape[0]) if trans_b else int(weight.shape[1])
        h_dt = str(h.dtype)
        need_grad = not bool(getattr(jt.flags, "no_grad", 0))
        self.h_req = need_grad and bool(h.requires_grad)
        self.w_req = need_grad and bool(weight.requires_grad)
        self.trans_b = trans_b
        self.chunk_size = chunk_size
        self.h_dt = h_dt

        ce_op = _get_ce_acl()
        with jt.no_grad():
            valid_all = jt.logical_and(target >= 0, target < V)
            if ignore_index is not None:
                valid_all = jt.logical_and(valid_all, target != ignore_index)
            h_det = h.detach()
            w_det = weight.detach()
            if not h_det.is_finished:
                jt.sync([h_det], False)
            loss_chunks = []
            for start in range(0, N, chunk_size):
                end = min(start + chunk_size, N)
                hc = h_det[start:end]
                tc = target[start:end]
                vc = valid_all[start:end]
                safe_tc = (tc * vc.cast(tc.dtype)).cast("int64")
                logits_c = _matmul_chunk(hc, w_det, trans_b)
                logits_f32 = logits_c.float32() if h_dt != "float32" else logits_c
                raw_loss_c = ce_op(logits_f32, safe_tc) * vc.float32()
                loss_chunks.append(raw_loss_c)
                jt.sync([raw_loss_c], False)
            out = jt.concat(loss_chunks, dim=0)
            if self.h_req or self.w_req:
                self.saved = (h_det, w_det, target.detach(), valid_all)
            else:
                self.saved = None
        return out.start_grad() if (self.h_req or self.w_req) else out

    def grad(self, grad_loss):
        if not (self.h_req or self.w_req) or self.saved is None:
            return None, None, None
        h_det, w_det, target, valid_all = self.saved
        N = int(h_det.shape[0])
        h_dt = self.h_dt
        trans_b = self.trans_b
        chunk_size = self.chunk_size
        ce_op = _get_ce_acl()
        grad_flat = grad_loss.reshape((-1,)).float32().detach()

        with jt.no_grad():
            dh_chunks = [] if self.h_req else None
            dW_acc = None
            for start in range(0, N, chunk_size):
                end = min(start + chunk_size, N)
                hc = h_det[start:end]
                tc = target[start:end]
                vc = valid_all[start:end]
                gc = grad_flat[start:end] * vc.float32()
                safe_tc = (tc * vc.cast(tc.dtype)).cast("int64")
                with jt.enable_grad():
                    logits_c = _matmul_chunk(hc, w_det, trans_b)
                    logits_f32 = logits_c.float32() if h_dt != "float32" else logits_c
                    logits_f32 = logits_f32.detach()
                    logits_f32.start_grad()
                    raw_loss_c = ce_op(logits_f32, safe_tc)
                    weighted_c = jt.ops.reduce(raw_loss_c * gc, "add", (0,), False)
                    dlogits_f32 = jt.grad(weighted_c, logits_f32)
                dlogits_c = dlogits_f32.detach().cast(h_dt) if h_dt != "float32" else dlogits_f32.detach()
                to_sync = []
                if self.h_req:
                    dh_c = _matmul_dh(dlogits_c, w_det, trans_b)
                    dh_chunks.append(dh_c)
                    to_sync.append(dh_c)
                if self.w_req:
                    dw_c = _matmul_dw(dlogits_c, hc, trans_b)
                    dW_acc = dw_c if dW_acc is None else (dW_acc + dw_c)
                    to_sync.append(dW_acc)
                if to_sync:
                    jt.sync(to_sync, False)
            dh = jt.concat(dh_chunks, dim=0) if self.h_req else None
            if dh is not None:
                dh._set_first_order_only()
            if dW_acc is not None:
                dW_acc._set_first_order_only()
            return dh, dW_acc, None


def _unfused_linear_ce(h_2d, weight, trans_b, target_1d, target_shape,
                       bias, ignore_index, reduction, out_dt):
    from jittor._core.dtypes import dtype_name as _dtype_name
    logits = _matmul_chunk(h_2d, weight, trans_b)
    if bias is not None:
        logits = logits + bias
    if out_dt == "float32" and _dtype_name(logits.dtype) != "float32":
        logits = logits.float32()
    if int(h_2d.shape[0]) == 0:
        # Preserve autograd connectivity for empty batches without dividing by 0
        # or calling reduction kernels over 0 rows.
        zero_anchor = (logits.sum() * 0.0).cast(out_dt)
        if reduction == "none":
            return jt.zeros(target_shape, dtype=out_dt) + zero_anchor
        if reduction == "sum":
            return zero_anchor
        return jt.array(float("nan"), dtype=out_dt) + zero_anchor
    loss = jt.nn.cross_entropy_loss(
        logits, target_1d, ignore_index=ignore_index, reduction=reduction,
    )
    if reduction == "none":
        loss = loss.reshape(target_shape)
    return loss.cast(out_dt) if _dtype_name(loss.dtype) != out_dt else loss


def fused_chunked_linear_ce(h, weight, trans_b, target, target_shape,
                            ignore_index, reduction, out_dt, chunk_size=1024):
    chunk_size = _validate_chunk_size(chunk_size)
    if int(h.shape[0]) == 0:
        return _unfused_linear_ce(
            h, weight, trans_b, target, target_shape,
            None, ignore_index, reduction, out_dt,
        )
    if reduction == "none":
        res = _FusedChunkedLinearCENone.apply(
            h, weight, target, trans_b, ignore_index, chunk_size
        ).reshape(target_shape)
    else:
        res = _FusedChunkedLinearCEReduced.apply(
            h, weight, target, trans_b, ignore_index, reduction, chunk_size
        )
    return res.cast(out_dt) if out_dt != "float32" else res


def fused_linear_cross_entropy(hidden, weight, target, *, bias=None,
                               ignore_index=-100, reduction="mean",
                               chunk_size=1024):
    """Explicit opt-in fused Linear + Cross-Entropy without materializing full logits.

    Uses the chunked ACL kernel on Ascend when ``bias is None`` and operands are
    contiguous floating-point tensors; falls back cleanly to standard
    ``linear + cross_entropy_loss`` on other backends or when bias is supplied.
    Preserves FP32 loss output for FP16/BF16 inputs so dynamic loss scaling
    (e.g. ``65536.0``) does not overflow FP16 before backward runs.
    """
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f"Unsupported reduction: {reduction!r}")
    chunk_size = _validate_chunk_size(chunk_size)
    if hidden.ndim < 2 or weight.ndim != 2:
        raise ValueError(
            f"fused_linear_cross_entropy expects hidden.ndim >= 2 and 2D weight, "
            f"got {tuple(hidden.shape)} and {tuple(weight.shape)}"
        )
    target_shape = tuple(int(s) for s in target.shape)
    h_2d = hidden.reshape((-1, int(hidden.shape[-1])))
    t_1d = target.reshape((-1,))
    if int(h_2d.shape[0]) != int(t_1d.shape[0]):
        raise ValueError(
            f"Target batch size {int(t_1d.shape[0])} does not match hidden rows {int(h_2d.shape[0])}"
        )
    from jittor._core.dtypes import dtype_name as _dtype_name
    from jittor._runtime.dispatch import dispatch_context
    h_dt = _dtype_name(hidden.dtype)
    # Keep FP32 loss for FP16/BF16 so AMP loss scaling (e.g. 65536.0) never
    # overflows FP16 before backward converts grad_loss to FP32.
    out_dt = "float32" if h_dt in ("float16", "bfloat16") else h_dt
    run_acl_fused = (
        bias is None
        and int(h_2d.shape[0]) > 0
        and dispatch_context(h_2d, weight).backend == "acl"
        and h_dt == _dtype_name(weight.dtype)
        and h_dt in ("float32", "float16", "bfloat16")
        and h_2d._storage_is_contiguous()
        and weight._storage_is_contiguous()
        and not jt.core.graph_capture_active()
        and not jt.core._state_capture_active()
    )
    if run_acl_fused:
        return fused_chunked_linear_ce(
            h_2d, weight, True, t_1d, target_shape,
            ignore_index, reduction, out_dt, chunk_size=chunk_size,
        )
    return _unfused_linear_ce(
        h_2d, weight, True, t_1d, target_shape,
        bias, ignore_index, reduction, out_dt,
    )
