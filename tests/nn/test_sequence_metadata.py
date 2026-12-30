import unittest
import numpy as np

import jittor as jt
from _helpers import capability
from jittor._runtime.dispatch import override_kernel, select_kernel


class TestSequenceMetadataOps(unittest.TestCase):
    def test_cpu_ragged_positions(self):
        with jt.flag_scope(use_cuda=0):
            req = jt.array(np.array([2, 0, 1], dtype=np.int32), dtype="int32")
            cu = jt.array(np.array([0, 3, 3, 5], dtype=np.int32), dtype="int32")
            base = jt.array(np.array([10, 4, 7], dtype=np.int32), dtype="int32")
            pos, sl = jt.nn.ragged_positions(req, cu, base, max_tokens=7, max_requests=5)
            np.testing.assert_array_equal(
                pos.numpy(), np.array([7, 8, 9, 4, 5, 0, 0], dtype=np.int64)
            )
            np.testing.assert_array_equal(
                sl.numpy(), np.array([10, 10, 6, 0, 0], dtype=np.int32)
            )

            # In-place buffers preserve prior tail in out_positions and zero tail in out_seq_lens
            out_p = jt.array(np.full((7,), 99, dtype=np.int64), dtype="int64")
            out_s = jt.array(np.full((5,), 77, dtype=np.int32), dtype="int32")
            rp, rs = jt.nn.ragged_positions(req, cu, base, out_positions=out_p, out_seq_lens=out_s)
            self.assertIs(rp, out_p)
            self.assertIs(rs, out_s)
            np.testing.assert_array_equal(
                out_p.numpy(), np.array([7, 8, 9, 4, 5, 99, 99], dtype=np.int64)
            )

            # Extreme INT64_MAX / INT64_MIN boundaries must not overflow or hang
            i64_max = (1 << 63) - 1
            i64_min = -(1 << 63)
            cu_ext = jt.array(np.array([i64_max - 10, i64_max], dtype=np.int64), dtype="int64")
            p_ext = jt.full((6,), 42, dtype="int64")
            s_ext = jt.zeros((1,), dtype="int64")
            jt.nn.ragged_positions(
                jt.array([0], dtype="int32"), cu_ext, jt.array([5], dtype="int64"),
                out_positions=p_ext, out_seq_lens=s_ext,
            )
            np.testing.assert_array_equal(p_ext.numpy(), np.full((6,), 42, dtype=np.int64))
            np.testing.assert_array_equal(s_ext.numpy(), np.array([15], dtype=np.int64))

            cu_span = jt.array(np.array([-5, i64_max], dtype=np.int64), dtype="int64")
            p_span = jt.zeros((4,), dtype="int64")
            s_span = jt.zeros((1,), dtype="int64")
            jt.nn.ragged_positions(
                jt.array([0], dtype="int32"), cu_span, jt.array([10], dtype="int64"),
                out_positions=p_span, out_seq_lens=s_span,
            )
            np.testing.assert_array_equal(p_span.numpy(), np.array([15, 16, 17, 18], dtype=np.int64))

            # num_reqs == 0 with seq_cap > 0 zeroes out_seq_lens
            s_zero = jt.full((3,), 7, dtype="int32")
            p_zero, s_zero_out = jt.nn.ragged_positions(
                jt.empty((0,), dtype="int32"),
                jt.array([0], dtype="int32"),
                jt.array([1], dtype="int32"),
                out_seq_lens=s_zero,
            )
            self.assertEqual(tuple(p_zero.shape), (0,))
            np.testing.assert_array_equal(s_zero_out.numpy(), np.zeros((3,), dtype=np.int32))

            # AMP 5/6 and auto_convert_64_to_32=1 preserve > 2^31 int64 values
            big_base = (1 << 35) + 7
            with jt.flag_scope(auto_mixed_precision_level=5, auto_convert_64_to_32=1):
                p_big, s_big = jt.nn.ragged_positions(
                    jt.array([0], dtype="int32"),
                    jt.array([0, 2], dtype="int64"),
                    jt.array([big_base], dtype="int64"),
                    out_seq_lens=jt.zeros((1,), dtype="int64"),
                )
            np.testing.assert_array_equal(p_big.numpy(), np.array([big_base, big_base + 1], dtype=np.int64))
            np.testing.assert_array_equal(s_big.numpy(), np.array([big_base + 2], dtype=np.int64))

            # ragged_gather_rows / ragged_scatter_suffix out_tokens=None and INT64_MIN safety
            tok_auto = jt.nn.ragged_gather_rows(
                jt.array([0], dtype="int32"),
                jt.array([0, 2], dtype="int32"),
                jt.array([[10, 20, 30]], dtype="int32"),
                jt.array([3], dtype="int32"),
                jt.array([1], dtype="int32"),
            )
            np.testing.assert_array_equal(tok_auto.numpy(), np.array([20, 30], dtype=np.int32))

            tok_suf, idx_suf = jt.nn.ragged_scatter_suffix(
                jt.array([0], dtype="int32"),
                jt.array([0, i64_min], dtype="int64"),
                jt.array([0, i64_max], dtype="int64"),
                jt.array([10], dtype="int32"),
                jt.array([1], dtype="int32"),
                jt.array([99], dtype="int32"),
                jt.array([[88, 77]], dtype="int32"),
                out_tokens=jt.full((4,), 5, dtype="int32"),
                out_suffix_indices=jt.zeros((2,), dtype="int64"),
            )
            # Mathematically beg = i64_min - i64_max < 0: must NOT wrap into [0, 4)
            np.testing.assert_array_equal(tok_suf.numpy(), np.full((4,), 5, dtype=np.int32))

            # Shared src/dst tables across groups: group 1 must still observe original src[0]
            shared_t = jt.array(np.array([[10, 11], [20, 21]], dtype=np.int32), dtype="int32")
            dst1 = jt.zeros((2, 2), dtype="int32")
            dsts_al, _ = jt.nn.paged_block_metadata(
                jt.array([1, 0], dtype="int32"),
                jt.array([0, 1, 2], dtype="int32"),
                jt.array([0, 0], dtype="int64"),
                [shared_t, shared_t],
                jt.array([[2, 2], [2, 2]], dtype="int32"),
                [4, 4],
                dst_block_tables=[shared_t, dst1],
                slot_enabled=[True, True],
            )
            np.testing.assert_array_equal(dsts_al[0].numpy(), np.array([[20, 21], [10, 11]], dtype=np.int32))
            np.testing.assert_array_equal(dsts_al[1].numpy(), np.array([[20, 21], [10, 11]], dtype=np.int32))
            np.testing.assert_array_equal(
                out_s.numpy(), np.array([10, 10, 6, 0, 0], dtype=np.int32)
            )

    def test_cpu_ragged_gather_rows(self):
        with jt.flag_scope(use_cuda=0):
            req = jt.array(np.array([1, 0, 2], dtype=np.int32), dtype="int32")
            cu = jt.array(np.array([0, 3, 5, 6], dtype=np.int32), dtype="int32")
            src = jt.array(
                np.array(
                    [
                        [10, 11, 12, 13, 14, 15],
                        [20, 21, 22, 23, 24, 25],
                        [30, 31, 32, 33, 34, 35],
                    ],
                    dtype=np.int32,
                ),
                dtype="int32",
            )
            # State 2 already completed prefill (base >= limit) -> skipped
            lim = jt.array(np.array([5, 6, 2], dtype=np.int32), dtype="int32")
            base = jt.array(np.array([2, 1, 2], dtype=np.int32), dtype="int32")
            out_tok = jt.array(np.full((6,), -9, dtype=np.int32), dtype="int32")
            out_la = jt.array(np.full((2, 3), -7, dtype=np.int32), dtype="int32")
            rt, rl = jt.nn.ragged_gather_rows(
                req, cu, src, lim, base, out_tokens=out_tok, out_lookahead=out_la
            )
            self.assertIs(rt, out_tok)
            self.assertIs(rl, out_la)
            # Req 0 (state 1, base 1, len 3): [21, 22, 23]; la: pos 4 -> 24, pos 5 -> 25
            # Req 1 (state 0, base 2, len 2): [12, 13]; la: pos 4 -> 14, pos 5 >= lim(5) -> 0
            # Req 2 (state 2, skipped): token[5] untouched (-9), la[:, 2] untouched (-7)
            np.testing.assert_array_equal(
                out_tok.numpy(), np.array([21, 22, 23, 12, 13, -9], dtype=np.int32)
            )
            np.testing.assert_array_equal(
                out_la.numpy(), np.array([[14, 24, -7], [0, 25, -7]], dtype=np.int32)
            )

    def test_cpu_ragged_scatter_suffix(self):
        with jt.flag_scope(use_cuda=0):
            req = jt.array(np.array([0, 1, 2], dtype=np.int32), dtype="int32")
            cu_q = jt.array(np.array([0, 4, 7, 10], dtype=np.int32), dtype="int32")
            cu_s = jt.array(np.array([0, 3, 4, 6], dtype=np.int32), dtype="int32")
            sl = jt.array(np.array([10, 5, 12], dtype=np.int32), dtype="int32")
            th = jt.array(np.array([8, 6, 10], dtype=np.int32), dtype="int32")
            first = jt.array(np.array([[101], [202], [303]], dtype=np.int32), dtype="int32")
            draft = jt.array(
                np.array([[11, 12, 13], [21, 22, 23], [31, 32, 33]], dtype=np.int32),
                dtype="int32",
            )
            out_tok = jt.array(np.full((10,), -1, dtype=np.int32), dtype="int32")
            rt, ri = jt.nn.ragged_scatter_suffix(
                req, cu_q, cu_s, sl, th, first, draft, out_tokens=out_tok, include_first=True
            )
            self.assertIs(rt, out_tok)
            # Req 0: count=3, q_end=4 -> indices [1,2,3], sl=10>8 -> tok[1]=101, tok[2..3]=11,12
            # Req 1: count=1, q_end=7 -> indices [6], sl=5<=6 -> no write
            # Req 2: count=2, q_end=10 -> indices [8,9], sl=12>10 -> tok[8]=303, tok[9]=31
            np.testing.assert_array_equal(
                ri.numpy(), np.array([1, 2, 3, 6, 8, 9], dtype=np.int64)
            )
            np.testing.assert_array_equal(
                out_tok.numpy(),
                np.array([-1, 101, 11, 12, -1, -1, -1, -1, 303, 31], dtype=np.int32),
            )

            # include_first=False writes only draft tokens
            out_tok2 = jt.array(np.full((10,), -1, dtype=np.int32), dtype="int32")
            _, _ = jt.nn.ragged_scatter_suffix(
                req, cu_q, cu_s, sl, th, first, draft, out_tokens=out_tok2, include_first=False
            )
            np.testing.assert_array_equal(
                out_tok2.numpy(),
                np.array([-1, 11, 12, 13, -1, -1, -1, -1, 31, 32], dtype=np.int32),
            )

    def test_cpu_paged_slot_mapping_and_block_metadata(self):
        with jt.flag_scope(use_cuda=0):
            cu = jt.array(np.array([0, 3, 5], dtype=np.int32), dtype="int32")
            pos = jt.array(np.array([0, 5, -1, 2, 100], dtype=np.int64), dtype="int64")
            bt = jt.array(np.array([[2, 4], [1, -1]], dtype=np.int32), dtype="int32")
            slots = jt.nn.paged_slot_mapping(cu, pos, bt, block_size=4, pad_value=-1, max_tokens=7)
            # Req 0: pos=0->2*4+0=8, pos=5->4*4+1=17, pos=-1->-1
            # Req 1: pos=2->1*4+2=6, pos=100->oob->-1; tail 5,6 -> -1
            np.testing.assert_array_equal(
                slots.numpy(), np.array([8, 17, -1, 6, -1, -1, -1], dtype=np.int64)
            )

            # Multi-group paged_block_metadata (2 groups, different block_sizes, group 1 slot disabled)
            req = jt.array(np.array([1, 0], dtype=np.int32), dtype="int32")
            src0 = jt.array(np.array([[10, 11, 12], [20, 21, 22]], dtype=np.int32), dtype="int32")
            src1 = jt.array(np.array([[3, 4], [5, 6]], dtype=np.int32), dtype="int32")
            nb = jt.array(np.array([[2, 3], [1, 2]], dtype=np.int32), dtype="int32")
            pos2 = jt.array(np.array([0, 5, 9, 1, 7], dtype=np.int64), dtype="int64")
            dsts, sm = jt.nn.paged_block_metadata(
                req, cu, pos2, [src0, src1], nb, [4, 8],
                slot_enabled=[True, False], pad_value=-1, max_tokens=6,
            )
            np.testing.assert_array_equal(
                dsts[0].numpy(), np.array([[20, 21, 22], [10, 11, 0]], dtype=np.int32)
            )
            np.testing.assert_array_equal(
                dsts[1].numpy(), np.array([[5, 6], [3, 0]], dtype=np.int32)
            )
            # Group 0 (bs=4): req0(state1): pos 0->80, 5->85, 9->89; req1(state0): pos 1->41, 7->47; tail->-1
            np.testing.assert_array_equal(
                sm.numpy()[0], np.array([80, 85, 89, 41, 47, -1], dtype=np.int64)
            )
            np.testing.assert_array_equal(
                sm.numpy()[1], np.full((6,), -1, dtype=np.int64)
            )

    def test_validation_errors(self):
        with jt.flag_scope(use_cuda=0):
            with self.assertRaises(ValueError):
                jt.nn.paged_slot_mapping(
                    jt.array([0, 1], dtype="int32"),
                    jt.array([0], dtype="int64"),
                    jt.zeros((1, 2), dtype="int32"),
                    block_size=0,
                )
            with self.assertRaises(ValueError):
                jt.nn.ragged_positions(
                    jt.array([0], dtype="int32"),
                    jt.array([0], dtype="int32"),
                    jt.array([0], dtype="int32"),
                )
            with self.assertRaises(ValueError):
                jt.nn.paged_block_metadata(
                    jt.array([0], dtype="int32"),
                    jt.array([0, 1], dtype="int32"),
                    jt.array([0], dtype="int64"),
                    [],
                    jt.array([1], dtype="int32"),
                    [],
                )

    @unittest.skipUnless(capability.check_accelerator("cuda", backend=jt).enabled, "CUDA required")
    def test_cuda_dispatch_and_parity(self):
        import jittor.backends.cuda.kernels.nn.sequence_metadata_cuda as cuda_mod

        with jt.flag_scope(use_cuda=1), jt.no_grad():
            req = jt.array(np.array([2, 0, 1], dtype=np.int32), dtype="int32")
            cu = jt.array(np.array([0, 3, 4, 7], dtype=np.int32), dtype="int32")
            base = jt.array(np.array([1, 2, 0], dtype=np.int32), dtype="int32")
            pos_out = jt.zeros((9,), dtype="int64")
            sl_out = jt.zeros((5,), dtype="int32")

            # 1. Verify REAL select_kernel dispatch BEFORE any override_kernel
            self.assertIs(
                select_kernel("nn.ragged_positions_cuda", req, cu, base, pos_out, sl_out),
                cuda_mod._ragged_positions_cuda.__wrapped__,
            )

            src_tok = jt.array(np.arange(30, dtype=np.int32).reshape(3, 10), dtype="int32")
            lim = jt.array(np.array([8, 9, 7], dtype=np.int32), dtype="int32")
            tok_out = jt.zeros((9,), dtype="int32")
            la_out = jt.zeros((2, 3), dtype="int32")
            self.assertIs(
                select_kernel("nn.ragged_gather_rows_cuda", req, cu, src_tok, lim, base, tok_out, la_out),
                cuda_mod._ragged_gather_rows_cuda.__wrapped__,
            )

            cu_s = jt.array(np.array([0, 2, 3, 5], dtype=np.int32), dtype="int32")
            sl_in = jt.array(np.array([10, 5, 11], dtype=np.int32), dtype="int32")
            th_in = jt.array(np.array([8, 8, 9], dtype=np.int32), dtype="int32")
            first = jt.array(np.array([100, 200, 300], dtype="int32"), dtype="int32")
            draft = jt.array(np.arange(9, dtype=np.int32).reshape(3, 3), dtype="int32")
            suf_out = jt.zeros((5,), dtype="int64")
            self.assertIs(
                select_kernel(
                    "nn.ragged_scatter_suffix_cuda",
                    req, cu, cu_s, sl_in, th_in, first, draft, tok_out, suf_out,
                ),
                cuda_mod._ragged_scatter_suffix_cuda.__wrapped__,
            )

            bt0 = jt.array(np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.int32), dtype="int32")
            bt1 = jt.array(np.array([[2, 3], [4, 5], [6, 7]], dtype=np.int32), dtype="int32")
            nb2 = jt.array(np.array([[2, 3, 1], [1, 2, 2]], dtype=np.int32), dtype="int32")
            dst0 = jt.zeros((3, 3), dtype="int32")
            dst1 = jt.zeros((3, 2), dtype="int32")
            sm_1 = jt.zeros((9,), dtype="int64")
            sm_2 = jt.zeros((2, 9), dtype="int64")
            self.assertIs(
                select_kernel("nn.paged_slot_mapping_cuda", cu, pos_out, bt0, req, sm_1),
                cuda_mod._paged_slot_mapping_cuda.__wrapped__,
            )
            self.assertIs(
                select_kernel("nn.paged_block_metadata_cuda", req, cu, pos_out, nb2, sm_2, bt0, bt1, dst0, dst1),
                cuda_mod._paged_block_metadata_cuda.__wrapped__,
            )

            # 2. Verify spy hit + non-None return for all 5 CUDA kernels
            hits = []

            def _make_spy(name, fn):
                def _wrapped(*args, **kwargs):
                    out = fn(*args, **kwargs)
                    self.assertIsNotNone(out)
                    hits.append(name)
                    return out
                return _wrapped

            with override_kernel(
                "nn.ragged_positions_cuda", "cuda",
                _make_spy("pos", cuda_mod._ragged_positions_cuda.__wrapped__),
            ), override_kernel(
                "nn.ragged_gather_rows_cuda", "cuda",
                _make_spy("gather", cuda_mod._ragged_gather_rows_cuda.__wrapped__),
            ), override_kernel(
                "nn.ragged_scatter_suffix_cuda", "cuda",
                _make_spy("scatter", cuda_mod._ragged_scatter_suffix_cuda.__wrapped__),
            ), override_kernel(
                "nn.paged_slot_mapping_cuda", "cuda",
                _make_spy("slots", cuda_mod._paged_slot_mapping_cuda.__wrapped__),
            ), override_kernel(
                "nn.paged_block_metadata_cuda", "cuda",
                _make_spy("meta", cuda_mod._paged_block_metadata_cuda.__wrapped__),
            ):
                jt.nn.ragged_positions(req, cu, base, out_positions=pos_out, out_seq_lens=sl_out)
                jt.nn.ragged_gather_rows(req, cu, src_tok, lim, base, out_tokens=tok_out, out_lookahead=la_out)
                jt.nn.ragged_scatter_suffix(
                    req, cu, cu_s, sl_in, th_in, first, draft,
                    out_tokens=tok_out, out_suffix_indices=suf_out,
                )
                jt.nn.paged_slot_mapping(cu, pos_out, bt0, 4, request_indices=req, out=sm_1)
                jt.nn.paged_block_metadata(
                    req, cu, pos_out, [bt0, bt1], nb2, [4, 8],
                    dst_block_tables=[dst0, dst1], out_slot_mappings=sm_2,
                    slot_enabled=[True, True],
                )
                jt.sync([pos_out, sl_out, tok_out, la_out, suf_out, sm_1, dst0, dst1, sm_2])

            self.assertEqual(hits, ["pos", "gather", "scatter", "slots", "meta"])

        # 3. CPU vs CUDA exact bit-for-bit parity (including lazy reader ordering & reuse_rows=True)
        req_np = np.array([2, 0, 1], dtype=np.int64)
        cu_np = np.array([0, 3, 3, 6], dtype=np.int32)
        base_np = np.array([2, 1, 5], dtype=np.int32)
        src_np = np.arange(36, dtype=np.int32).reshape(3, 12)
        lim_np = np.array([4, 10, 9], dtype=np.int32)
        cu_s_np = np.array([0, 2, 2, 5], dtype=np.int32)
        sl_np = np.array([10, 2, 12], dtype=np.int32)
        th_np = np.array([5, 8, 9], dtype=np.int32)
        first_np = np.array([[500, 501], [600, 601], [700, 701]], dtype=np.int32)
        draft_np = np.arange(12, dtype=np.int32).reshape(3, 4) + 100
        bt0_np = np.array([[1, 3, -1], [2, 0, 5], [4, 6, 7]], dtype=np.int32)
        bt1_np = np.array([[0, 2], [3, 1], [5, -1]], dtype=np.int32)
        nb_np = np.array([[2, 3, 2], [2, 2, 1]], dtype=np.int32)

        results = {}
        for use_cuda in (0, 1):
            with jt.flag_scope(use_cuda=use_cuda), jt.no_grad():
                r_v = jt.array(req_np, dtype="int64")
                cu_v = jt.array(cu_np, dtype="int32")
                b_v = jt.array(base_np, dtype="int32")
                pos_v = jt.full((8,), 55, dtype="int64")
                sl_v = jt.full((5,), 44, dtype="int32")
                # Lazy reader before in-place write must see initial values
                lazy_pos_before = pos_v.clone()
                jt.nn.ragged_positions(r_v, cu_v, b_v, out_positions=pos_v, out_seq_lens=sl_v)

                tok_v = jt.full((8,), -9, dtype="int32")
                la_v = jt.full((2, 3), -8, dtype="int32")
                jt.nn.ragged_gather_rows(
                    r_v, cu_v, jt.array(src_np, dtype="int32"),
                    jt.array(lim_np, dtype="int32"), b_v,
                    out_tokens=tok_v, out_lookahead=la_v,
                )
                suf_v = jt.zeros((5,), dtype="int64")
                jt.nn.ragged_scatter_suffix(
                    r_v, cu_v, jt.array(cu_s_np, dtype="int32"),
                    jt.array(sl_np, dtype="int32"), jt.array(th_np, dtype="int32"),
                    jt.array(first_np, dtype="int32"), jt.array(draft_np, dtype="int32"),
                    out_tokens=tok_v, out_suffix_indices=suf_v,
                )
                sm1_v = jt.nn.paged_slot_mapping(
                    cu_v, pos_v, jt.array(bt0_np, dtype="int32"), 4,
                    request_indices=r_v, pad_value=-1, max_tokens=8,
                )
                dsts_v, sm2_v = jt.nn.paged_block_metadata(
                    r_v, cu_v, pos_v,
                    [jt.array(bt0_np, dtype="int32"), jt.array(bt1_np, dtype="int32")],
                    jt.array(nb_np, dtype="int32"), [4, 8],
                    slot_enabled=[True, True], pad_value=-1, max_tokens=8,
                )
                # reuse_rows=True must leave dst tables untouched
                sentinel_d0 = jt.full((3, 3), 99, dtype="int32")
                sentinel_d1 = jt.full((3, 2), 88, dtype="int32")
                _, sm2_reuse = jt.nn.paged_block_metadata(
                    r_v, cu_v, pos_v,
                    [jt.array(bt0_np, dtype="int32"), jt.array(bt1_np, dtype="int32")],
                    jt.array(nb_np, dtype="int32"), [4, 8],
                    dst_block_tables=[sentinel_d0, sentinel_d1],
                    slot_enabled=[True, False], reuse_rows=True, pad_value=-1, max_tokens=8,
                )
                results[use_cuda] = (
                    lazy_pos_before.numpy(),
                    pos_v.numpy(),
                    sl_v.numpy(),
                    tok_v.numpy(),
                    la_v.numpy(),
                    suf_v.numpy(),
                    sm1_v.numpy(),
                    dsts_v[0].numpy(),
                    dsts_v[1].numpy(),
                    sm2_v.numpy(),
                    sentinel_d0.numpy(),
                    sentinel_d1.numpy(),
                    sm2_reuse.numpy(),
                )

        np.testing.assert_array_equal(results[1][0], np.full((8,), 55, dtype=np.int64))
        for idx in range(1, len(results[0])):
            np.testing.assert_array_equal(results[1][idx], results[0][idx])

        # 4. CUDA view/slice aliasing, extreme INT64 boundaries, tail caps, reuse_rows=True on aliased src==dst,
        #    and explicit CPU inputs under use_cuda=1
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            # Native slice/view output aliasing must safely preserve uncorrupted results
            buf_v = jt.array(np.arange(10, dtype=np.int64), dtype="int64")
            buf_v.sync()
            p_slice = buf_v[4:8]
            s_slice = buf_v[0:3]
            jt.nn.ragged_positions(
                jt.array([0, 1], dtype="int32"),
                jt.array([0, 2, 4], dtype="int32"),
                jt.array([10, 20], dtype="int32"),
                out_positions=p_slice,
                out_seq_lens=s_slice,
            )
            np.testing.assert_array_equal(p_slice.numpy(), np.array([10, 11, 20, 21], dtype=np.int64))
            np.testing.assert_array_equal(s_slice.numpy(), np.array([12, 22, 0], dtype=np.int64))

            # Input/output aliasing (dst = src[:2] with swapped request order) must match CPU
            src_al = jt.array(np.array([[10, 11], [20, 21], [30, 31]], dtype=np.int32), dtype="int32")
            src_al.sync()
            dst_al = src_al[:2]
            dsts_cu, _ = jt.nn.paged_block_metadata(
                jt.array([1, 0], dtype="int32"),
                jt.array([0, 1, 2], dtype="int32"),
                jt.array([0, 0], dtype="int64"),
                [src_al],
                jt.array([[2, 2, 2]], dtype="int32"),
                [4],
                dst_block_tables=[dst_al],
                slot_enabled=[True],
            )
            np.testing.assert_array_equal(dsts_cu[0].numpy(), np.array([[20, 21], [10, 11]], dtype=np.int32))

            # reuse_rows=True with dst_block_tables=src_block_tables MUST still execute on CUDA
            t_reuse = jt.array(np.array([[2, 5], [7, 1]], dtype=np.int32), dtype="int32")
            t_reuse.sync()
            sm_reuse = jt.full((1, 4), -1, dtype="int64")
            sm_reuse.sync()
            reuse_hits = []
            raw_meta = cuda_mod._paged_block_metadata_cuda.__wrapped__

            def _reuse_spy(*args, **kwargs):
                out = raw_meta(*args, **kwargs)
                if out is not None:
                    reuse_hits.append(1)
                return out

            with override_kernel("nn.paged_block_metadata_cuda", "cuda", _reuse_spy):
                _, sm_reuse_out = jt.nn.paged_block_metadata(
                    jt.array([1, 0], dtype="int32"),
                    jt.array([0, 2, 3], dtype="int32"),
                    jt.array([1, 5, 2], dtype="int64"),
                    [t_reuse],
                    jt.array([[2, 2]], dtype="int32"),
                    [4],
                    dst_block_tables=[t_reuse],
                    out_slot_mappings=sm_reuse,
                    slot_enabled=[True],
                    reuse_rows=True,
                )
            self.assertEqual(reuse_hits, [1])
            np.testing.assert_array_equal(
                sm_reuse_out.numpy(), np.array([[29, 5, 10, -1]], dtype=np.int64)
            )

            # Tail preservation on CUDA when max_tokens < len(out) and max_requests < len(out_seq_lens)
            p_tail = jt.full((6,), 99, dtype="int64")
            s_tail = jt.full((4,), 77, dtype="int32")
            jt.nn.ragged_positions(
                jt.array([0], dtype="int32"),
                jt.array([0, 3], dtype="int32"),
                jt.array([10], dtype="int32"),
                out_positions=p_tail,
                out_seq_lens=s_tail,
                max_tokens=2,
                max_requests=2,
            )
            np.testing.assert_array_equal(p_tail.numpy(), np.array([10, 11, 99, 99, 99, 99], dtype=np.int64))
            np.testing.assert_array_equal(s_tail.numpy(), np.array([13, 0, 77, 77], dtype=np.int32))

            # INT64_MAX empty clamped span on CUDA must not corrupt memory or hang
            i64_max = (1 << 63) - 1
            p_ext_cu = jt.full((4,), 33, dtype="int64")
            s_ext_cu = jt.zeros((1,), dtype="int64")
            jt.nn.ragged_positions(
                jt.array([0], dtype="int32"),
                jt.array(np.array([i64_max - 10, i64_max], dtype=np.int64), dtype="int64"),
                jt.array([5], dtype="int64"),
                out_positions=p_ext_cu,
                out_seq_lens=s_ext_cu,
            )
            np.testing.assert_array_equal(p_ext_cu.numpy(), np.full((4,), 33, dtype=np.int64))
            np.testing.assert_array_equal(s_ext_cu.numpy(), np.array([15], dtype=np.int64))

            # Explicit CPU inputs under use_cuda=1 must remain on CPU (never migrated to CUDA)
            with jt.flag_scope(use_cuda=0):
                cpu_req = jt.array([0], dtype="int32").cpu()
                cpu_cu = jt.array([0, 2], dtype="int32").cpu()
                cpu_base = jt.array([3], dtype="int32").cpu()
                cpu_out_p = jt.zeros((2,), dtype="int64").cpu()
            rp_cpu, rs_cpu = jt.nn.ragged_positions(
                cpu_req, cpu_cu, cpu_base, out_positions=cpu_out_p,
            )
            self.assertEqual(int(rp_cpu.placement_backend), 0)
            self.assertEqual(int(rs_cpu.placement_backend), 0)
            np.testing.assert_array_equal(rp_cpu.numpy(), np.array([3, 4], dtype=np.int64))
            np.testing.assert_array_equal(rs_cpu.numpy(), np.array([5], dtype=np.int32))

    def test_review_regressions_cpu_and_cuda(self):
        devices = [0, 1] if capability.check_accelerator("cuda", backend=jt).enabled else [0]
        for use_cuda in devices:
            with jt.flag_scope(use_cuda=use_cuda), jt.no_grad():
                # P0-1: inactive/stale KV blocks past num_blocks must emit pad_value (reuse_rows False & True)
                src_bt = jt.array(np.array([[7, 99]], dtype=np.int32), dtype="int32")
                for nb_val in (1, 0, -2):
                    for reuse in (False, True):
                        dsts, sm = jt.nn.paged_block_metadata(
                            jt.array([0], dtype="int32"),
                            jt.array([0, 1], dtype="int32"),
                            jt.array([4], dtype="int64"),
                            [src_bt],
                            jt.array([[nb_val]], dtype="int32"),
                            [4],
                            reuse_rows=reuse,
                            pad_value=-1,
                        )
                        np.testing.assert_array_equal(sm.numpy(), np.array([[-1]], dtype=np.int64))

                # P0-2: duplicate request states in ragged_gather_rows lookahead keep last active request deterministically
                for _ in range(5):
                    out_t = jt.full((3,), -1, dtype="int32")
                    out_la = jt.full((1, 1), -1, dtype="int32")
                    jt.nn.ragged_gather_rows(
                        jt.array([0, 0], dtype="int32"),
                        jt.array([0, 1, 3], dtype="int32"),
                        jt.array([[10, 20, 30, 40]], dtype="int32"),
                        jt.array([4], dtype="int32"),
                        jt.array([0], dtype="int32"),
                        out_tokens=out_t,
                        out_lookahead=out_la,
                    )
                    np.testing.assert_array_equal(out_la.numpy(), np.array([[30]], dtype=np.int32))

                # P1-3: overlapping ragged intervals (non-monotonic cu_query_lens / suffix > query span) match CPU deterministically
                out_p = jt.full((4,), -1, dtype="int64")
                out_s = jt.zeros((3,), dtype="int64")
                jt.nn.ragged_positions(
                    jt.array([0, 1, 2], dtype="int32"),
                    jt.array([0, 3, 1, 4], dtype="int32"),
                    jt.array([10, 20, 30], dtype="int32"),
                    out_positions=out_p,
                    out_seq_lens=out_s,
                )
                np.testing.assert_array_equal(out_p.numpy(), np.array([10, 30, 31, 32], dtype=np.int64))

                # P1-4: int32 overflow raises OverflowError (no silent wrap) & int64 inputs default seq_lens to int64
                with self.assertRaises(OverflowError):
                    jt.nn.ragged_positions(
                        jt.array([0], dtype="int32"),
                        jt.array([0, 1], dtype="int32"),
                        jt.array([2147483647], dtype="int32"),
                    )
                _, sl_i64 = jt.nn.ragged_positions(
                    jt.array([0], dtype="int32"),
                    jt.array([0, 1], dtype="int64"),
                    jt.array([2147483647], dtype="int64"),
                )
                self.assertEqual(str(sl_i64.dtype), "int64")
                np.testing.assert_array_equal(sl_i64.numpy(), np.array([2147483648], dtype=np.int64))

                slot_i32 = jt.full((1,), 55, dtype="int32")
                with self.assertRaises(OverflowError):
                    jt.nn.paged_slot_mapping(
                        jt.array([0, 1], dtype="int32"),
                        jt.array([0], dtype="int64"),
                        jt.array([[1073741824]], dtype="int32"),
                        block_size=4,
                        out=slot_i32,
                    )
                np.testing.assert_array_equal(slot_i32.numpy(), np.array([55], dtype=np.int32))
                with self.assertRaises(OverflowError):
                    jt.nn.paged_slot_mapping(
                        jt.array([0, 1], dtype="int32"),
                        jt.array([0], dtype="int64"),
                        jt.array([[0]], dtype="int32"),
                        block_size=4,
                        pad_value=(1 << 40),
                        out=slot_i32,
                    )

                # P1-5: overlapping writable outputs rejected upfront without mutation
                shared_out = jt.full((4,), 77, dtype="int32")
                with self.assertRaises(ValueError):
                    jt.nn.ragged_positions(
                        jt.array([0], dtype="int32"),
                        jt.array([0, 2], dtype="int32"),
                        jt.array([1], dtype="int32"),
                        out_positions=shared_out,
                        out_seq_lens=shared_out,
                    )
                np.testing.assert_array_equal(shared_out.numpy(), np.full((4,), 77, dtype=np.int32))

                # P1-6: ragged_gather_rows stops packed token copy at logical row_limits
                out_lim = jt.full((4,), -9, dtype="int32")
                jt.nn.ragged_gather_rows(
                    jt.array([0], dtype="int32"),
                    jt.array([0, 4], dtype="int32"),
                    jt.array([[10, 11, 12, 99, 99]], dtype="int32"),
                    jt.array([3], dtype="int32"),
                    jt.array([1], dtype="int32"),
                    out_tokens=out_lim,
                )
                np.testing.assert_array_equal(out_lim.numpy(), np.array([11, 12, -9, -9], dtype=np.int32))


if __name__ == "__main__":
    unittest.main()


def test_sequence_metadata_p0_int64_max_interval_narrowing_and_keep_graph():
    """P0-1: cu_query_lens near INT64_MAX with clamped empty interval (lo > hi)
    must not overflow signed int64 in paged_slot_mapping or paged_block_metadata.
    P1-2: ragged_scatter_suffix must raise OverflowError on int64->int32 token narrowing
    without mutating caller buffers.
    P1-3: overflow under keep_graph=2 must raise OverflowError instead of silently succeeding."""
    import pytest
    from tests._helpers import capability as _cap

    for dev_cuda in ([0, 1] if _cap.check_accelerator("cuda", backend=jt).enabled else [0]):
        with jt.flag_scope(use_cuda=dev_cuda):
            req = jt.array(np.array([0], dtype=np.int32), dtype="int32")
            cu_q = jt.array(np.array([0, 2], dtype=np.int32), dtype="int32")
            cu_s = jt.array(np.array([0, 2], dtype=np.int32), dtype="int32")
            sl = jt.array(np.array([5], dtype=np.int32), dtype="int32")
            th = jt.array(np.array([0], dtype=np.int32), dtype="int32")
            fv_big = jt.array(np.array([4294967303], dtype=np.int64), dtype="int64")
            st_ok = jt.array(np.array([[11]], dtype=np.int32), dtype="int32")
            out_tok = jt.full((2,), -9, dtype="int32")
            out_suf = jt.full((2,), -8, dtype="int32")
            with pytest.raises(OverflowError):
                jt.nn.ragged_scatter_suffix(
                    req, cu_q, cu_s, sl, th, fv_big, st_ok,
                    out_tokens=out_tok, out_suffix_indices=out_suf,
                )
            np.testing.assert_array_equal(out_tok.numpy(), np.array([-9, -9], dtype=np.int32))
            np.testing.assert_array_equal(out_suf.numpy(), np.array([-8, -8], dtype=np.int32))

            with pytest.raises(OverflowError):
                jt.nn.ragged_scatter_suffix(req, cu_q, cu_s, sl, th, fv_big, st_ok)

            i64_max = (1 << 63) - 1
            cu_hi = jt.array(np.array([i64_max - 1, i64_max], dtype=np.int64), dtype="int64")
            pos1 = jt.array(np.array([0], dtype=np.int64), dtype="int64")
            bt1 = jt.array(np.array([[1]], dtype=np.int32), dtype="int32")
            for out_dt in ("int32", "int64"):
                out_s = jt.full((1,), -5, dtype=out_dt)
                res_s = jt.nn.paged_slot_mapping(
                    cu_hi, pos1, bt1, block_size=4, pad_value=-1, max_tokens=1, out=out_s,
                )
                jt.sync_all(True)
                np.testing.assert_array_equal(res_s.numpy(), np.array([-5], dtype=out_dt))

                nb1 = jt.array(np.array([[1]], dtype=np.int32), dtype="int32")
                dst_bt = jt.full((1, 1), -3, dtype=out_dt)
                out_sm = jt.full((1, 1), -5, dtype=out_dt)
                res_bt, res_sm = jt.nn.paged_block_metadata(
                    req, cu_hi, pos1, [bt1], nb1, [4],
                    dst_block_tables=[dst_bt], out_slot_mappings=out_sm,
                    pad_value=-1, max_tokens=1,
                )
                jt.sync_all(True)
                np.testing.assert_array_equal(res_bt[0].numpy(), np.array([[1]], dtype=out_dt))
                np.testing.assert_array_equal(res_sm.numpy(), np.array([[-5]], dtype=out_dt))

            if dev_cuda == 1:
                bt_ovf = jt.array(np.array([[1 << 30]], dtype=np.int64), dtype="int64")
                cu_1 = jt.array(np.array([0, 1], dtype=np.int32), dtype="int32")
                out_ovf = jt.full((1,), -7, dtype="int32")
                with jt.flag_scope(keep_graph=2):
                    with pytest.raises(OverflowError):
                        jt.nn.paged_slot_mapping(
                            cu_1, pos1, bt_ovf, block_size=4, pad_value=-1, out=out_ovf,
                        )
                np.testing.assert_array_equal(out_ovf.numpy(), np.array([-7], dtype=np.int32))


def test_sequence_metadata_reuse_rows_overlap_and_cuda_graph_replay():
    """P1-1: reuse_rows=True must reject out_slot_mappings overlapping any dst_block_table
    while allowing read-only dst_block_tables to alias each other.
    P2-1: valid int64 paged_slot_mapping captures and replays with updated inputs on CUDA."""
    import pytest
    devs = [0, 1] if jt.has_cuda else [0]
    for dev_cuda in devs:
        with jt.flag_scope(use_cuda=dev_cuda), jt.no_grad():
            req = jt.array(np.array([0], dtype=np.int32), dtype="int32")
            cu = jt.array(np.array([0, 1], dtype=np.int32), dtype="int32")
            pos = jt.array(np.array([0], dtype=np.int64), dtype="int64")
            src_bt = jt.array(np.array([[7]], dtype=np.int64), dtype="int64")
            nb = jt.array(np.array([[1]], dtype=np.int32), dtype="int32")

            # Identical buffer: shared as both dst_block_tables[0] and out_slot_mappings
            shared = jt.array(np.array([[99]], dtype=np.int64), dtype="int64")
            with pytest.raises(ValueError, match="overlap"):
                jt.nn.paged_block_metadata(
                    req, cu, pos, [src_bt], nb, [4],
                    dst_block_tables=[shared], out_slot_mappings=shared, reuse_rows=True,
                )
            np.testing.assert_array_equal(shared.numpy(), np.array([[99]], dtype=np.int64))

            # Overlapping slice views from the same backing tensor
            backing = jt.array(np.array([[11, 22], [33, 44]], dtype=np.int64), dtype="int64")
            dst_view = backing[:1, :1]
            slot_view = backing[:1, :1]
            with pytest.raises(ValueError, match="overlap"):
                jt.nn.paged_block_metadata(
                    req, cu, pos, [src_bt], nb, [4],
                    dst_block_tables=[dst_view], out_slot_mappings=slot_view, reuse_rows=True,
                )
            np.testing.assert_array_equal(backing.numpy(), np.array([[11, 22], [33, 44]], dtype=np.int64))

            # Read-only dst_block_tables aliasing each other with disjoint out_slot_mappings stays allowed
            aliased_dst = jt.array(np.array([[55]], dtype=np.int64), dtype="int64")
            out_sm = jt.full((2, 1), -1, dtype="int64")
            nb2 = jt.array(np.array([[1], [1]], dtype=np.int32), dtype="int32")
            dsts, sm = jt.nn.paged_block_metadata(
                req, cu, pos, [src_bt, src_bt], nb2, [4, 4],
                dst_block_tables=[aliased_dst, aliased_dst], out_slot_mappings=out_sm, reuse_rows=True,
            )
            np.testing.assert_array_equal(dsts[0].numpy(), np.array([[55]], dtype=np.int64))
            np.testing.assert_array_equal(dsts[1].numpy(), np.array([[55]], dtype=np.int64))
            np.testing.assert_array_equal(sm.numpy(), np.array([[28], [28]], dtype=np.int64))

            # P2-1: actual jt.capture_step recording & replay on CUDA with int64 output and changed inputs
            if dev_cuda == 1:
                cu_g = jt.array(np.array([0, 2], dtype=np.int32), dtype="int32")
                pos_g = jt.array(np.array([0, 1], dtype=np.int64), dtype="int64")
                bt_g = jt.array(np.array([[3, 5]], dtype=np.int64), dtype="int64")

                def step(cu_in, pos_in, bt_in):
                    return jt.nn.paged_slot_mapping(
                        cu_in, pos_in, bt_in, block_size=4, pad_value=-1, max_tokens=2,
                    )

                captured = jt.capture_step(step)
                for _ in range(5):
                    r1 = captured(cu_g, pos_g, bt_g)
                    r1.sync()
                np.testing.assert_array_equal(r1.numpy(), np.array([12, 13], dtype=np.int64))
                self_graph_hits = captured.stats.get("graph", 0)
                assert self_graph_hits > 0, f"Expected CUDA graph replay hits, got {captured.stats} refused={captured.graph_refused!r}"
                # Update inputs in-place and replay
                pos_g.assign(jt.array(np.array([4, 5], dtype=np.int64), dtype="int64"))
                r2 = captured(cu_g, pos_g, bt_g)
                r2.sync()
                np.testing.assert_array_equal(r2.numpy(), np.array([20, 21], dtype=np.int64))
                assert captured.stats.get("graph", 0) > self_graph_hits
