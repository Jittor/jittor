from pathlib import Path


SOURCE = Path(__file__).resolve().parents[4] / "backends/acl/src/acl_fused_ascendc.cc"


def test_ascendc_uses_shared_buffers_for_high_fan_in_and_fan_out():
    source = SOURCE.read_text()
    assert "const bool shared_streamed_in = n_streamed_in >= 3;" in source
    assert "const bool shared_streamed_out = n_out >= 3;" in source
    assert "TBuf<QuePosition::VECCALC> bqi" in source
    assert "TBuf<QuePosition::VECCALC> bqo" in source
    assert "TQue<QuePosition::VECIN, 2> qi" in source
    assert "TQue<QuePosition::VECOUT, 2> qo" in source


def test_ascendc_shared_event_lifetimes_are_balanced_and_outer_scoped():
    source = SOURCE.read_text()
    for event in ("MTE2_V", "V_MTE2", "MTE3_V", "V_MTE3"):
        assert source.count(f"AllocEventID<HardEvent::{event}>") == 2
        assert source.count(f"GetTPipePtr()->ReleaseEventID<HardEvent::{event}>") == 2
    assert "ReleaseEventID<HardEvent::" not in source.replace("GetTPipePtr()->ReleaseEventID<HardEvent::", "")
    assert source.count("bool v_mte2_pending = false;") == 2
    assert source.count("bool mte3_v_pending = false;") == 2
    assert "if (v_mte2_pending) WaitFlag<HardEvent::V_MTE2>" in source
    assert "if (mte3_v_pending) WaitFlag<HardEvent::MTE3_V>" in source

    red = source[source.index("jt_asc_red_kernel") : source.index("jt_asc_launch_red")]
    alloc_pos = red.index("AllocEventID<HardEvent::MTE2_V>")
    rb_pos = red.index("for (uint32_t rb")
    bi_pos = red.index("for (uint32_t bi")
    release_pos = red.index("GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>")
    assert alloc_pos < rb_pos < bi_pos < release_pos
    assert "if (r_start == r_end)" not in red
