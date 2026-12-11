"""Chrome trace (chrome://tracing, Perfetto) export of a ProfileResult."""

import json
import os

from ._demangle import demangle

_HOST_PID, _DEVICE_PID = 1, 2
_OP, _GRAPH_LAUNCH, _RANGE = 0, 1, 2


def _us(ns, t0):
    return (ns - t0) / 1e3


def write_chrome_trace(result, path):
    t0 = result.t0
    s = result.strings
    events = [
        {"ph": "M", "pid": _HOST_PID, "name": "process_name", "args": {"name": "host"}},
        {"ph": "M", "pid": _HOST_PID, "tid": 1, "name": "thread_name", "args": {"name": "executor"}},
        {"ph": "M", "pid": _HOST_PID, "tid": 2, "name": "thread_name", "args": {"name": "operators"}},
    ]
    has_ranges = any(o["kind"] == _RANGE for o in result.op_records)
    if has_ranges:
        events.append({"ph": "M", "pid": _HOST_PID, "tid": 3, "name": "thread_name", "args": {"name": "ranges"}})
    for b in result.batches:
        events.append({"ph": "X", "pid": _HOST_PID, "tid": 1, "name": "executor batch %d" % b["batch"],
                       "ts": _us(b["t_begin"], t0), "dur": (b["t_end"] - b["t_begin"]) / 1e3,
                       "args": {"planning_us": (b["t_planned"] - b["t_begin"]) / 1e3 if b["t_planned"] else None,
                                "compile_us": (b["t_compiled"] - b["t_planned"]) / 1e3 if b["t_compiled"] else None,
                                "parent": b["parent"]}})
    for w in result.waits:
        events.append({"ph": "X", "pid": _HOST_PID, "tid": 1, "name": "device wait",
                       "ts": _us(w["t_begin"], t0), "dur": (w["t_end"] - w["t_begin"]) / 1e3})
    for o in result.op_records:
        tid = 3 if o["kind"] == _RANGE else 2
        args = {"seq": o["seq"], "alloc_us": (o["t_alloc"] - o["t_start"]) / 1e3}
        if o["shapes"] > 0:
            args["inputs"] = s[o["shapes"]]
        if o["site"] >= 0:
            args["site"] = s[o["site"]]
        if o["out_bytes"]:
            args["out_bytes"] = o["out_bytes"]
        if o["compile_ns"]:
            args["compile_us"] = o["compile_ns"] / 1e3
        if o.get("range", -1) >= 0:
            args["range"] = o["range"]
        events.append({"ph": "X", "pid": _HOST_PID, "tid": tid, "name": s[o["name"]],
                       "ts": _us(o["t_start"], t0), "dur": (o["t_end"] - o["t_start"]) / 1e3,
                       "args": args})
    for index, t in enumerate(result.steps):
        events.append({"ph": "i", "s": "g", "pid": _HOST_PID, "tid": 1, "name": "step %d" % index,
                       "ts": _us(t, t0)})
    devices_seen = set()
    streams = set()
    flow_id = 0
    for r in result.kernel_records + result.copy_records:
        dev = max(int(r.get("device", 0)), 0)
        dev_pid = _DEVICE_PID + dev
        devices_seen.add((dev_pid, dev))
        tid = 1000 + r["stream"]
        streams.add((dev_pid, tid))
        op = result._by_seq.get(r["seq"])
        op_name = s[op["name"]] if op is not None else None
        raw_name = r["name"]
        if raw_name == "jittor_nvrtc_kernel" and op_name:
            display_name = "jittor_nvrtc_kernel [%s]" % op_name
        else:
            display_name = demangle(raw_name)
        dur_ns = max(r["end"] - r["start"], 0)
        args = {"correlation": r["correlation"], "device": dev}
        if display_name != raw_name:
            args["raw_name"] = raw_name
        if op is not None:
            args["operator"] = op_name
            args["seq"] = op["seq"]
        if r.get("graph"):
            args["graph"] = r["graph"]
        if "grid" in r:
            args["grid"] = list(r["grid"])
            args["block"] = list(r["block"])
            args["registers"] = r.get("registers", 0)
            args["shared_memory"] = r.get("shared_memory", 0)
        if "bytes" in r:
            args["bytes"] = r["bytes"]
            if dur_ns > 0 and r["bytes"] > 0:
                args["bandwidth_gb_s"] = round(r["bytes"] / float(dur_ns), 2)
        events.append({"ph": "X", "pid": dev_pid, "tid": tid, "name": display_name,
                       "ts": _us(r["start"], t0), "dur": dur_ns / 1e3, "args": args})
        if op is not None:
            flow_id += 1
            src_tid = 3 if op["kind"] == _RANGE else 2
            events.append({"ph": "s", "id": flow_id, "pid": _HOST_PID, "tid": src_tid,
                           "ts": _us(op["t_start"], t0), "name": "launch", "cat": "launch"})
            events.append({"ph": "f", "bp": "e", "id": flow_id, "pid": dev_pid, "tid": tid,
                           "ts": _us(r["start"], t0), "name": "launch", "cat": "launch"})
    if not devices_seen:
        events.append({"ph": "M", "pid": _DEVICE_PID, "name": "process_name", "args": {"name": "device"}})
    else:
        for dev_pid, dev in sorted(devices_seen):
            label = "device" if len(devices_seen) == 1 and dev == 0 else ("device %d" % dev)
            events.append({"ph": "M", "pid": dev_pid, "name": "process_name", "args": {"name": label}})
    for dev_pid, tid in sorted(streams):
        events.append({"ph": "M", "pid": dev_pid, "tid": tid, "name": "thread_name",
                       "args": {"name": "stream %d" % (tid - 1000)}})
    memory = result.memory
    if memory is not None:
        timeline = memory.timeline
        if timeline:
            step = max(1, len(timeline) // 20000)
            indices = set(range(0, len(timeline), step))
            indices.add(len(timeline) - 1)
            # Always preserve the peak point when downsampling.
            peak_idx = max(range(len(timeline)), key=lambda idx: timeline[idx][1] + timeline[idx][2])
            indices.add(peak_idx)
            for idx in sorted(indices):
                t, allocated, temp, reserved = timeline[idx]
                events.append({"ph": "C", "pid": _HOST_PID, "name": "device memory (MiB)", "ts": _us(t, t0),
                               "args": {"allocated": allocated / 2**20, "workspace": temp / 2**20,
                                        "reserved": reserved / 2**20}})
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "w") as out:
        json.dump({"traceEvents": events, "displayTimeUnit": "ms"}, out)
