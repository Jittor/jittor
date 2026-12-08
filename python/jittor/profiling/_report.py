"""The result of one ``jt.profile`` region: host split, device split, tables."""

import json
import os
from collections import defaultdict

from ._demangle import compact_kernel_name, demangle
from ._memory import _fmt as _fmt_bytes

OP, GRAPH_LAUNCH, RANGE = 0, 1, 2


def _ms(ns):
    return "%.3f ms" % (ns / 1e6)


def _us(ns):
    return "%.1f" % (ns / 1e3)


def _merge(intervals):
    merged = []
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if not merged or a > merged[-1][1]:
            merged.append([a, b])
        elif b > merged[-1][1]:
            merged[-1][1] = b
    return merged


def _union(intervals):
    return sum(b - a for a, b in _merge(intervals))


def _union_diff(intervals, subtract):
    """Total duration of ``intervals`` not covered by ``subtract``."""
    base = _merge(intervals)
    if not base:
        return 0
    sub = _merge(subtract)
    if not sub:
        return sum(b - a for a, b in base)
    total = 0
    j = 0
    n_sub = len(sub)
    for a, b in base:
        cur = a
        while j < n_sub and sub[j][1] <= cur:
            j += 1
        k = j
        while k < n_sub and sub[k][0] < b:
            if sub[k][0] > cur:
                total += sub[k][0] - cur
            if sub[k][1] > cur:
                cur = sub[k][1]
            if cur >= b:
                break
            k += 1
        if cur < b:
            total += b - cur
    return total


def _short(text, width):
    return text if len(text) <= width else text[:width - 3] + "..."


def _short_left(text, width):
    """Keep the end: for a call site that is the file name and line."""
    return text if len(text) <= width else "..." + text[-(width - 3):]


def _site(path):
    import os
    try:
        rel = os.path.relpath(path)
    except ValueError:
        return path
    return rel if not rel.startswith("..") else path


class OpStat:
    """One row of the operator table (all times in ns)."""

    __slots__ = ("name", "shapes", "calls", "host_ns", "alloc_ns", "wait_ns", "device_ns",
                 "kernels", "sites", "out_bytes", "kind")

    def __init__(self, name, shapes, kind):
        self.name, self.shapes, self.kind = name, shapes, kind
        self.calls = self.host_ns = self.alloc_ns = self.wait_ns = self.device_ns = 0
        self.kernels = 0
        self.out_bytes = 0
        self.sites = defaultdict(int)

    @property
    def top_site(self):
        return max(self.sites.items(), key=lambda kv: kv[1])[0] if self.sites else ""


class ProfileResult:
    """Everything one profiled region measured.

    ``host``    -- the wall time split into Python/graph construction, executor
                   planning, compilation, operator launch, device waits and
                   device-graph launches (ns; these parts sum to ``wall_ns``);
    ``device``  -- kernel/copy time from CUPTI (None when CUPTI is missing);
    ``ops``     -- one record per launched operator;
    ``memory``  -- a :class:`MemoryReport` when memory tracing was on;
    ``python``  -- sampled host time per Python call site when requested;
    ``replay``  -- device-graph launches and graph-replay counters.
    """

    def __init__(self, *, t0, t1, strings, ops, batches, waits, kernels, copies,
                 correlation, device_note, memory, python, replay, steps, truncated,
                 on_host=False, stacks=None, dropped_device_records=0,
                 fallbacks=0, cupti_version=None, cupti_library=None):
        self.t0, self.t1 = t0, t1
        self.wall_ns = max(t1 - t0, 0)
        self.strings = strings
        self.op_records = ops
        self.batches = batches
        self.waits = waits
        self.kernel_records = kernels
        self.copy_records = copies
        self.device_note = device_note
        self.memory = memory
        self.python = python
        self.replay = replay
        self.steps = steps
        self.truncated = truncated
        self.on_host = on_host
        self.dropped_device_records = int(dropped_device_records)
        self.fallbacks = int(fallbacks)
        self.cupti_version = cupti_version
        self.cupti_library = cupti_library
        # Stack id -> frames ({"name", "filename", "line"}, innermost first),
        # when the profile recorded stacks.
        self.stacks = stacks
        self._by_seq = {op["seq"]: op for op in ops}
        self._op_wait = self._waits_inside_ops()
        for rec in kernels + copies:
            rec["seq"] = correlation.get(rec["correlation"], -1)
        self.host = self._host_split()
        self.device = self._device_split() if device_note is None else None

    def _waits_inside_ops(self):
        """Device waits that happened while an operator was being launched:
        a blocking copy or allocation inside the op, charged to the innermost
        enclosing operator (handling nested batches/operators)."""
        ops = sorted(((o["t_start"], o["t_end"], o["seq"]) for o in self.op_records if o["kind"] == OP),
                     key=lambda x: (x[0], -x[1], x[2]))
        waits = sorted(self.waits, key=lambda w: w["t_begin"])
        out = defaultdict(int)
        active = []
        idx = 0
        n_ops = len(ops)
        for w in waits:
            wb, we = w["t_begin"], w["t_end"]
            while idx < n_ops and ops[idx][0] <= wb:
                while active and active[-1][1] <= ops[idx][0]:
                    active.pop()
                active.append(ops[idx])
                idx += 1
            while active and active[-1][1] <= wb:
                active.pop()
            for o_start, o_end, seq in reversed(active):
                if o_start <= wb and we <= o_end:
                    out[seq] += max(we - wb, 0)
                    break
        return out

    # -- host ---------------------------------------------------------------
    @staticmethod
    def _overlap(a0, a1, b0, b1):
        if a1 <= a0 or b1 <= b0:
            return 0
        lo = a0 if a0 > b0 else b0
        hi = a1 if a1 < b1 else b1
        return hi - lo if hi > lo else 0

    def _host_split(self):
        batches = self.batches
        by_id = {b["batch"]: b for b in batches}
        children_of = defaultdict(list)
        for b in batches:
            if b["parent"] in by_id:
                children_of[b["parent"]].append((b["t_begin"], b["t_end"]))
        waits_in = defaultdict(list)
        outside_waits = []
        for w in self.waits:
            if w["batch"] in by_id:
                waits_in[w["batch"]].append((w["t_begin"], w["t_end"]))
            else:
                outside_waits.append((w["t_begin"], w["t_end"]))

        planning = compile_ = launch = wait = 0
        top = 0
        for b in batches:
            t_begin = b["t_begin"]
            t_end = b["t_end"]
            if t_end <= t_begin:
                continue
            t_planned = b["t_planned"] if b["t_planned"] and b["t_planned"] >= t_begin else 0
            t_compiled = b["t_compiled"] if b["t_compiled"] and t_planned and b["t_compiled"] >= t_planned else 0
            # Partition [t_begin, t_end] into its active phases, handling
            # incomplete batches (e.g. aborted during planning or compile).
            p_end = min(t_planned, t_end) if t_planned else t_end
            c_start = p_end
            c_end = min(t_compiled, t_end) if t_compiled else (t_end if t_planned else p_end)
            r_start = c_end
            r_end = t_end if t_compiled else c_end

            child_p = child_c = child_r = 0
            for cb, ce in children_of.get(b["batch"], ()):
                child_p += self._overlap(t_begin, p_end, cb, ce)
                child_c += self._overlap(c_start, c_end, cb, ce)
                child_r += self._overlap(r_start, r_end, cb, ce)

            wait_p = wait_c = wait_r = 0
            for wb, we in waits_in.get(b["batch"], ()):
                wait_p += self._overlap(t_begin, p_end, wb, we)
                wait_c += self._overlap(c_start, c_end, wb, we)
                wait_r += self._overlap(r_start, r_end, wb, we)

            planning += max((p_end - t_begin) - child_p - wait_p, 0)
            compile_ += max((c_end - c_start) - child_c - wait_c, 0)
            launch += max((r_end - r_start) - child_r - wait_r, 0)
            wait += wait_p + wait_c + wait_r
            if b["parent"] not in by_id:
                top += t_end - t_begin

        top_batches = [(b["t_begin"], b["t_end"]) for b in batches
                       if b["t_end"] > b["t_begin"] and b["parent"] not in by_id]
        graph_ops = [(o["t_start"], o["t_end"]) for o in self.op_records
                     if o["kind"] == GRAPH_LAUNCH and o["batch"] not in by_id
                     and o["t_end"] > o["t_start"]]
        direct_ops = [(o["t_start"], o["t_end"]) for o in self.op_records
                      if o["kind"] == OP and o["batch"] not in by_id
                      and o["t_end"] > o["t_start"]]
        outside_wait = _union(outside_waits)
        graph = _union_diff(graph_ops, top_batches + outside_waits)
        direct_launch = _union_diff(direct_ops, top_batches + graph_ops + outside_waits)
        launch += direct_launch

        launched = [o for o in self.op_records if o["kind"] == OP]
        # An operator compiles its kernel the first time it runs; that is
        # compilation, not launching.
        in_ops = min(sum(max(o["compile_ns"], 0) for o in launched), launch)
        compile_ += in_ops
        launch -= in_ops
        return {
            "wall": self.wall_ns,
            "python_and_graph_build": max(self.wall_ns - top - graph - direct_launch - outside_wait, 0),
            "executor_planning": planning,
            "executor_compile": compile_,
            "operator_launch": launch,
            "device_wait": wait + outside_wait,
            "graph_launch": graph,
            "batches": len(batches),
            "operators": len(launched),
            "operator_alloc": sum(max(o["t_alloc"] - o["t_start"], 0) for o in launched),
        }

    # -- device ---------------------------------------------------------------
    def _device_split(self):
        records = self.kernel_records + self.copy_records
        clamped = [(max(r["start"], self.t0), min(r["end"], self.t1)) for r in records]
        clamped = [(a, b) for a, b in clamped if b > a]
        busy = _union(clamped)
        kernel_ns = sum(max(r["end"] - r["start"], 0) for r in self.kernel_records)
        copy_ns = sum(max(r["end"] - r["start"], 0) for r in self.copy_records)
        copy_bytes = sum(max(r.get("bytes", 0), 0) for r in self.copy_records)
        copy_bw = (copy_bytes / float(copy_ns)) if copy_ns > 0 and copy_bytes > 0 else 0.0
        attributed = sum(max(r["end"] - r["start"], 0) for r in records if r["seq"] in self._by_seq)
        return {"busy": busy, "kernel": kernel_ns, "copy": copy_ns,
                "copy_bytes": copy_bytes, "copy_bandwidth_gb_s": copy_bw,
                "kernels": len(self.kernel_records), "copies": len(self.copy_records),
                "attributed": attributed,
                "utilization": min(busy / float(self.wall_ns), 1.0) if self.wall_ns else 0.0,
                "cupti_version": self.cupti_version,
                "cupti_library": self.cupti_library}

    @property
    def bound(self):
        """"device-bound", "host-bound" or "mixed", with the evidence."""
        wall = float(self.wall_ns) or 1.0
        wait = self.host["device_wait"] / wall
        if self.on_host:
            return "host (CPU) execution", "the region runs on the CPU; every part of it is host time"
        if self.device is not None:
            util = self.device["utilization"]
            if util >= 0.8:
                return "device-bound", "device busy %.0f%% of wall time" % (100 * util)
            if util < 0.5:
                h = self.host
                return "host-bound", (
                    "device idle %.0f%% of wall time; host: %.0f%% Python + graph construction, "
                    "%.0f%% executor planning/launch, %.0f%% waiting on the device" % (
                        100 * (1 - util), 100 * h["python_and_graph_build"] / wall,
                        100 * (h["executor_planning"] + h["executor_compile"] + h["operator_launch"]
                               + h["graph_launch"]) / wall, 100 * wait))
            return "mixed", "device busy %.0f%%, host waiting on device %.0f%%" % (100 * util, 100 * wait)
        if wait >= 0.5:
            return "device-bound (estimated)", "host waited on the device %.0f%% of wall time; no device timing" % (100 * wait)
        if wait < 0.1:
            return "host-bound (estimated)", "host waited on the device only %.0f%% of wall time; no device timing" % (100 * wait)
        return "mixed (estimated)", "host waited on the device %.0f%%; no device timing" % (100 * wait)

    # -- tables ---------------------------------------------------------------
    def op_stats(self, group_by_shapes=False):
        stats = {}
        device = defaultdict(int)
        kernels = defaultdict(int)
        unattributed_ns = 0
        unattributed_kernels = 0
        for r in self.kernel_records + self.copy_records:
            dur = max(r["end"] - r["start"], 0)
            seq = r["seq"]
            if seq in self._by_seq:
                device[seq] += dur
                kernels[seq] += 1
            else:
                unattributed_ns += dur
                unattributed_kernels += 1
        for o in self.op_records:
            name = self.strings[o["name"]]
            shapes = self.strings[o["shapes"]] if o["shapes"] > 0 else ""
            key = (name, shapes if group_by_shapes else "")
            st = stats.get(key)
            if st is None:
                st = stats[key] = OpStat(name, shapes, o["kind"])
            st.calls += 1
            wait = self._op_wait.get(o["seq"], 0)
            st.wait_ns += wait
            st.host_ns += max(o["t_end"] - o["t_start"] - wait - o["compile_ns"], 0)
            st.alloc_ns += max(o["t_alloc"] - o["t_start"], 0)
            st.device_ns += device.get(o["seq"], 0)
            st.kernels += kernels.get(o["seq"], 0)
            st.out_bytes += o["out_bytes"]
            if o["site"] >= 0:
                st.sites[_site(self.strings[o["site"]])] += 1
        if unattributed_ns or unattributed_kernels:
            st = stats[("(device work outside any operator)", "")] = OpStat(
                "(device work outside any operator)", "", -1)
            st.device_ns = unattributed_ns
            st.kernels = unattributed_kernels
        return list(stats.values())

    def table(self, sort_by="device_time", row_limit=20, group_by_shapes=False, width=48):
        """The operator table, like ``torch.profiler``'s ``key_averages().table()``."""
        rows = self.op_stats(group_by_shapes)
        keys = {"device_time": lambda s: (s.device_ns, s.host_ns),
                "host_time": lambda s: (s.host_ns, s.device_ns),
                "calls": lambda s: (s.calls, s.device_ns, s.host_ns),
                "name": lambda s: s.name}
        if sort_by not in keys:
            raise ValueError("sort_by must be one of %s" % sorted(keys))
        rows.sort(key=keys[sort_by], reverse=sort_by != "name")
        total_dev = float(sum(r.device_ns for r in rows)) or 1.0
        total_host = float(sum(r.host_ns for r in rows)) or 1.0
        header = "%-*s %6s %10s %6s %9s %10s %6s %8s %7s  %s" % (
            width, "operator", "calls", "host us", "host%", "wait us", "device us", "dev%",
            "dev avg", "kernels", "input shapes" if group_by_shapes else "call site")
        lines = [header, "-" * len(header)]
        for r in rows[:row_limit]:
            extra = _short(r.shapes, 70) if group_by_shapes else _short_left(r.top_site, 60)
            dev_pct = ("%5.1f%%" % (100 * r.device_ns / total_dev)) if self.device is not None else "   n/a"
            lines.append("%-*s %6d %10s %5.1f%% %9s %10s %6s %8s %7d  %s" % (
                width, _short(r.name, width), r.calls, _us(r.host_ns), 100 * r.host_ns / total_host,
                _us(r.wait_ns) if r.wait_ns else "",
                _us(r.device_ns) if self.device is not None else "n/a",
                dev_pct,
                _us(r.device_ns / r.calls) if r.calls and self.device is not None else "",
                r.kernels, extra))
        if len(rows) > row_limit:
            lines.append("... %d more rows" % (len(rows) - row_limit))
        return "\n".join(lines)

    def _kernel_label(self, rec):
        raw = rec["name"]
        op = self._by_seq.get(rec["seq"])
        op_name = self.strings[op["name"]] if op else None
        if raw == "jittor_nvrtc_kernel" and op_name:
            display = "jittor_nvrtc_kernel [%s]" % op_name
            return display, display, raw, op_name
        full = demangle(raw)
        display = compact_kernel_name(raw)
        return display, full, raw, op_name

    def kernel_details(self):
        """Detailed per-kernel/copy stats with demangled names and copy bandwidth."""
        stats = {}
        for r in self.kernel_records + self.copy_records:
            display, full, raw, op_name = self._kernel_label(r)
            dur = max(r["end"] - r["start"], 0)
            nbytes = max(r.get("bytes", 0), 0)
            entry = stats.get(display)
            if entry is None:
                entry = stats[display] = {
                    "name": display,
                    "demangled_name": full,
                    "raw_name": raw,
                    "calls": 0,
                    "device_ns": 0,
                    "bytes": 0,
                    "ops": set(),
                }
            entry["calls"] += 1
            entry["device_ns"] += dur
            entry["bytes"] += nbytes
            entry["ops"].add(op_name if op_name else "(outside any operator)")
        rows = []
        for entry in stats.values():
            bw = (entry["bytes"] / float(entry["device_ns"])) if (
                entry["bytes"] > 0 and entry["device_ns"] > 0) else None
            rows.append({
                "name": entry["name"],
                "demangled_name": entry["demangled_name"],
                "raw_name": entry["raw_name"],
                "calls": entry["calls"],
                "device_ns": entry["device_ns"],
                "bytes": entry["bytes"],
                "bandwidth_gb_s": bw,
                "ops": sorted(entry["ops"]),
            })
        rows.sort(key=lambda row: (-row["device_ns"], -row["calls"], row["name"]))
        return rows

    def kernel_stats(self):
        return [(row["name"], row["calls"], row["device_ns"], row["ops"])
                for row in self.kernel_details()]

    def kernel_table(self, row_limit=15, width=60):
        if self.device is None:
            return "device kernels: unavailable (%s)" % self.device_note
        rows = self.kernel_details()
        total_dev = float(sum(r["device_ns"] for r in rows)) or 1.0
        header = "%-*s %6s %11s %6s %7s  %s" % (
            width, "kernel", "calls", "device us", "dev%", "GB/s", "issued by")
        lines = [header, "-" * len(header)]
        for row in rows[:row_limit]:
            bw = ("%7.1f" % row["bandwidth_gb_s"]) if row["bandwidth_gb_s"] is not None else ""
            lines.append("%-*s %6d %11s %5.1f%% %7s  %s" % (
                width, _short(row["name"], width), row["calls"], _us(row["device_ns"]),
                100.0 * row["device_ns"] / total_dev, bw,
                _short(", ".join(row["ops"]), 60)))
        if len(rows) > row_limit:
            lines.append("... %d more rows" % (len(rows) - row_limit))
        return "\n".join(lines)

    def api_stats(self):
        """Sampled host time grouped by innermost jittor/torch framework API."""
        if self.python is None:
            return []
        apis = getattr(self.python, "apis", None) or {}
        if not apis:
            return []
        apis_ns = getattr(self.python, "apis_ns", None) or {}
        per = getattr(self.python, "interval", 0.001) * 1e9
        rows = []
        total_ns = 0
        for api, samples in apis.items():
            ns = int(apis_ns[api]) if api in apis_ns else int(samples * per)
            total_ns += ns
            rows.append({"api": api, "samples": int(samples), "sampled_ns": ns})
        denom = float(total_ns) or 1.0
        for row in rows:
            row["pct"] = 100.0 * row["sampled_ns"] / denom
        rows.sort(key=lambda row: (-row["sampled_ns"], -row["samples"], row["api"]))
        return rows

    def api_table(self, row_limit=10, width=56):
        if self.python is None:
            return "framework APIs: unavailable (python=False)"
        rows = self.api_stats()
        header = "%-*s %8s %12s %6s" % (width, "framework API", "samples", "sampled us", "share")
        lines = [header, "-" * len(header)]
        for row in rows[:row_limit]:
            lines.append("%-*s %8d %12s %5.1f%%" % (
                width, _short_left(row["api"], width), row["samples"],
                _us(row["sampled_ns"]), row["pct"]))
        if len(rows) > row_limit:
            lines.append("... %d more rows" % (len(rows) - row_limit))
        return "\n".join(lines)

    def range_stats(self):
        """Aggregate ``record_function`` ranges, including lazy operators built
        inside each range even when those operators run later at sync."""
        ranges = [o for o in self.op_records if o["kind"] == RANGE]
        if not ranges:
            return []
        dev_by_seq = defaultdict(int)
        kern_by_seq = defaultdict(int)
        for r in self.kernel_records + self.copy_records:
            seq = r["seq"]
            if seq >= 0:
                dev_by_seq[seq] += max(r["end"] - r["start"], 0)
                kern_by_seq[seq] += 1
        children_by_range = defaultdict(list)
        for o in self.op_records:
            if o["kind"] == OP and o.get("range", -1) >= 0:
                children_by_range[o["range"]].append(o)
        grouped = {}
        for r in ranges:
            name = self.strings[r["name"]]
            entry = grouped.get(name)
            if entry is None:
                entry = grouped[name] = {
                    "name": name,
                    "calls": 0,
                    "host_wall_ns": 0,
                    "ops": 0,
                    "op_launch_ns": 0,
                    "device_ns": 0,
                    "kernels": 0,
                }
            seq = r["seq"]
            entry["calls"] += 1
            entry["host_wall_ns"] += max(r["t_end"] - r["t_start"], 0)
            entry["device_ns"] += dev_by_seq.get(seq, 0)
            entry["kernels"] += kern_by_seq.get(seq, 0)
            for child in children_by_range.get(seq, ()):
                cseq = child["seq"]
                wait = self._op_wait.get(cseq, 0)
                entry["ops"] += 1
                entry["op_launch_ns"] += max(
                    child["t_end"] - child["t_start"] - wait - child["compile_ns"], 0)
                entry["device_ns"] += dev_by_seq.get(cseq, 0)
                entry["kernels"] += kern_by_seq.get(cseq, 0)
        rows = list(grouped.values())
        rows.sort(key=lambda row: (-row["device_ns"], -row["op_launch_ns"], -row["host_wall_ns"], row["name"]))
        return rows

    def range_table(self, row_limit=15, width=40):
        rows = self.range_stats()
        header = "%-*s %6s %11s %6s %11s %11s %7s" % (
            width, "range", "calls", "host us", "ops", "launch us", "device us", "kernels")
        lines = [header, "-" * len(header)]
        for row in rows[:row_limit]:
            lines.append("%-*s %6d %11s %6d %11s %11s %7d" % (
                width, _short(row["name"], width), row["calls"], _us(row["host_wall_ns"]),
                row["ops"], _us(row["op_launch_ns"]),
                _us(row["device_ns"]) if self.device is not None else "n/a", row["kernels"]))
        if len(rows) > row_limit:
            lines.append("... %d more rows" % (len(rows) - row_limit))
        return "\n".join(lines)

    def step_stats(self):
        """Per-step breakdown delimited by calls to ``prof.step()``."""
        marks = sorted(t for t in self.steps if self.t0 <= t <= self.t1)
        if not marks:
            return []
        bounds = [self.t0] + marks + [self.t1]
        ops_list = [o for o in self.op_records if o["kind"] in (OP, GRAPH_LAUNCH)]
        dev_records = self.kernel_records + self.copy_records
        rows = []
        last_idx = len(bounds) - 2
        for idx in range(len(bounds) - 1):
            a, b = bounds[idx], bounds[idx + 1]
            in_ops = [o for o in ops_list if (a <= o["t_start"] <= b if idx == last_idx else a <= o["t_start"] < b)]
            in_batches = [bt for bt in self.batches
                          if (a <= bt["t_begin"] <= b if idx == last_idx else a <= bt["t_begin"] < b)]
            compile_ns = sum(max(o["compile_ns"], 0) for o in in_ops)
            for bt in self.batches:
                tp = bt["t_planned"]
                tc = bt["t_compiled"]
                if tp and tc > tp:
                    compile_ns += self._overlap(a, b, tp, tc)
            wait_ns = sum(self._overlap(a, b, w["t_begin"], w["t_end"]) for w in self.waits)
            if self.device is not None:
                clamped = [(max(r["start"], a), min(r["end"], b)) for r in dev_records]
                clamped = [(x, y) for x, y in clamped if y > x]
                dev_busy = _union(clamped)
            else:
                dev_busy = None
            rows.append({
                "step": idx,
                "wall_ns": max(b - a, 0),
                "compile_ns": compile_ns,
                "device_wait_ns": wait_ns,
                "device_busy_ns": dev_busy,
                "ops": len(in_ops),
                "batches": len(in_batches),
            })
        # Standard loop pattern calls `prof.step()` at the end of each step.
        # If no operators or graph launches started after the final `step()`
        # mark, the trailing `[marks[-1], t1]` slice is just `__exit__`'s
        # `sync_all` draining async GPU work from the last step.
        if len(rows) > 1 and rows[-1]["ops"] == 0:
            tail = rows.pop()
            if self.device is not None and tail["device_busy_ns"]:
                last_a = bounds[len(rows) - 1]
                clamped = [(max(r["start"], last_a), min(r["end"], self.t1)) for r in dev_records]
                clamped = [(x, y) for x, y in clamped if y > x]
                rows[-1]["device_busy_ns"] = _union(clamped)
        return rows

    def step_table(self, row_limit=20):
        rows = self.step_stats()
        if not rows:
            return "steps: none recorded (call prof.step() inside the profiled region)"
        header = "%5s %12s %11s %11s %12s %6s %7s" % (
            "step", "wall ms", "compile ms", "wait ms", "dev busy ms", "ops", "batches")
        lines = [header, "-" * len(header)]
        for row in rows[:row_limit]:
            busy = ("%.3f" % (row["device_busy_ns"] / 1e6)) if row["device_busy_ns"] is not None else "n/a"
            lines.append("%5d %12.3f %11.3f %11.3f %12s %6d %7d" % (
                row["step"], row["wall_ns"] / 1e6, row["compile_ns"] / 1e6,
                row["device_wait_ns"] / 1e6, busy, row["ops"], row["batches"]))
        if len(rows) > row_limit:
            lines.append("... %d more steps" % (len(rows) - row_limit))
        return "\n".join(lines)

    @property
    def diagnostics(self):
        """Actionable performance anomalies detected in this region."""
        issues = []
        h = self.host
        if self.fallbacks > 0:
            issues.append(
                "%d CPU backend fallback(s) occurred inside the profiled region" % self.fallbacks)
        if h["batches"] >= 5 and h["operators"] > 0:
            ops_per_batch = h["operators"] / float(h["batches"])
            if ops_per_batch <= 2.0:
                issues.append(
                    "low batch density (%.1f ops/batch across %d batches) -- check for "
                    "implicit per-op sync/flush" % (ops_per_batch, h["batches"]))
        if self.device is not None:
            total_dev = self.device["kernel"] + self.device["copy"]
            if total_dev >= 100_000:
                unattr_frac = 1.0 - self.device["attributed"] / float(total_dev)
                if unattr_frac > 0.20:
                    issues.append(
                        "%.1f%% of device work is outside any traced operator" % (100.0 * unattr_frac))
        op_rows = [r for r in self.op_stats() if r.kind == OP and r.wait_ns >= 500_000]
        if op_rows:
            worst = max(op_rows, key=lambda r: r.wait_ns)
            issues.append(
                "operator %r blocked on device wait for %s (%d calls)" % (
                    worst.name, _ms(worst.wait_ns), worst.calls))
        if self.memory is not None:
            cached = max(self.memory.end[1] - self.memory.end[0], 0)
            if self.memory.fragmentation >= 0.80 and cached >= (256 << 20):
                issues.append(
                    "high allocator fragmentation (%.0f%% across %s cached)" % (
                        100.0 * self.memory.fragmentation, _fmt_bytes(cached)))
        return issues

    def to_dict(self):
        """JSON-serializable summary of this profile for logging and A/B diffs."""
        verdict, basis = self.bound
        ops = []
        for row in sorted(self.op_stats(), key=lambda r: (-r.device_ns, -r.host_ns, r.name)):
            ops.append({
                "name": row.name,
                "kind": row.kind,
                "calls": row.calls,
                "host_ns": row.host_ns,
                "alloc_ns": row.alloc_ns,
                "wait_ns": row.wait_ns,
                "device_ns": row.device_ns,
                "kernels": row.kernels,
                "out_bytes": row.out_bytes,
                "top_site": row.top_site,
            })
        return {
            "schema_version": 1,
            "wall_ns": self.wall_ns,
            "on_host": self.on_host,
            "host": dict(self.host),
            "device": dict(self.device) if self.device is not None else None,
            "device_note": self.device_note,
            "bound": {"verdict": verdict, "basis": basis},
            "fallbacks": self.fallbacks,
            "truncated": self.truncated,
            "dropped_device_records": self.dropped_device_records,
            "replay": {
                "graph_launches": self.replay["graph_launches"],
                "sources": [
                    {"name": name, "delta": dict(delta), "refused": refused}
                    for name, delta, refused in self.replay["sources"]
                ],
            },
            "diagnostics": self.diagnostics,
            "steps": self.step_stats(),
            "ops": ops,
            "kernels": self.kernel_details() if self.device is not None else [],
            "ranges": self.range_stats(),
            "apis": self.api_stats(),
            "memory": self.memory.to_dict() if self.memory is not None else None,
        }

    def save_json(self, path):
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        with open(path, "w", encoding="utf-8") as out:
            json.dump(self.to_dict(), out, indent=2)
        return path

    def diff(self, baseline, top=10):
        """Format an A/B comparison of ``self`` against ``baseline`` (a
        :class:`ProfileResult`, :class:`Profile`, or dict from :meth:`to_dict`)."""
        if hasattr(baseline, "to_dict"):
            base = baseline.to_dict()
        elif isinstance(baseline, dict):
            base = baseline
        else:
            raise TypeError("baseline must be a ProfileResult, Profile, or dict, not %r" % (type(baseline),))
        cur = self.to_dict()

        def _delta_line(label, b_val, c_val, fmt=_ms, show_speedup=False):
            diff_val = c_val - b_val
            sign = "+" if diff_val >= 0 else "-"
            pct = ("%+6.1f%%" % (100.0 * diff_val / b_val)) if b_val else "    n/a"
            extra = ""
            if show_speedup and b_val > 0 and c_val > 0:
                ratio = b_val / float(c_val)
                extra = "  (%.2fx %s)" % (ratio if ratio >= 1.0 else (1.0 / ratio),
                                          "faster" if ratio >= 1.0 else "slower")
            return "  %-26s %12s -> %12s  (%s%s, %s)%s" % (
                label, fmt(b_val), fmt(c_val), sign, fmt(abs(diff_val)), pct, extra)

        lines = ["jt.profile diff (baseline -> current)"]
        lines.append(_delta_line("wall", base["wall_ns"], cur["wall_ns"], show_speedup=True))
        bh, ch = base["host"], cur["host"]
        for key, label in (("python_and_graph_build", "Python + graph build"),
                           ("executor_planning", "executor planning"),
                           ("executor_compile", "JIT compile / lookup"),
                           ("operator_launch", "operator launch"),
                           ("device_wait", "waiting on device"),
                           ("graph_launch", "device graph launch")):
            lines.append(_delta_line(label, bh.get(key, 0), ch.get(key, 0)))

        bd, cd = base.get("device"), cur.get("device")
        if bd is not None and cd is not None:
            lines.append("Device")
            lines.append(_delta_line("device busy", bd.get("busy", 0), cd.get("busy", 0), show_speedup=True))
            lines.append(_delta_line("device kernels", bd.get("kernel", 0), cd.get("kernel", 0)))
            lines.append(_delta_line("device copies", bd.get("copy", 0), cd.get("copy", 0)))

        bm, cm = base.get("memory"), cur.get("memory")
        if bm is not None and cm is not None:
            lines.append("Memory")
            lines.append(_delta_line("peak allocated", bm.get("peak_allocated", 0),
                                     cm.get("peak_allocated", 0), fmt=_fmt_bytes))
            lines.append(_delta_line("peak incl. workspaces", bm.get("peak_with_workspace", 0),
                                     cm.get("peak_with_workspace", 0), fmt=_fmt_bytes))
            lines.append(_delta_line("peak reserved", bm.get("peak_reserved", 0),
                                     cm.get("peak_reserved", 0), fmt=_fmt_bytes))

        def _delta_table(title, b_rows, c_rows, metric):
            b_map = defaultdict(int)
            c_map = defaultdict(int)
            for r in b_rows:
                b_map[r["name"]] += r.get(metric, 0)
            for r in c_rows:
                c_map[r["name"]] += r.get(metric, 0)
            items = []
            for name in set(b_map) | set(c_map):
                bv, cv = b_map[name], c_map[name]
                if bv == cv:
                    continue
                items.append((name, bv, cv, cv - bv))
            if not items:
                return []
            items.sort(key=lambda x: -abs(x[3]))
            out = ["", "%s (by %s)" % (title, metric)]
            header = "%-44s %10s %10s %11s %8s" % ("name", "base us", "cur us", "delta us", "change")
            out.append(header)
            out.append("-" * len(header))
            for name, bv, cv, dv in items[:top]:
                if bv == 0:
                    tag = "new"
                elif cv == 0:
                    tag = "gone"
                else:
                    tag = "%+6.1f%%" % (100.0 * dv / bv)
                out.append("%-44s %10s %10s %+11.1f %8s" % (
                    _short(name, 44), _us(bv), _us(cv), dv / 1e3, tag))
            return out

        op_metric = "device_ns" if (bd is not None and cd is not None) else "host_ns"
        lines.extend(_delta_table("Top operator deltas", base.get("ops", []), cur.get("ops", []), op_metric))
        if bd is not None and cd is not None:
            lines.extend(_delta_table("Top kernel deltas", base.get("kernels", []), cur.get("kernels", []), "device_ns"))
        return "\n".join(lines)

    def site_stats(self):
        """Per Python call site: host launch time and device time of the
        operators it built (and sampled host time, if sampling was on)."""
        sites = defaultdict(lambda: {"ops": 0, "launch_ns": 0, "device_ns": 0, "sampled_ns": 0})
        device = defaultdict(int)
        for r in self.kernel_records + self.copy_records:
            device[r["seq"]] += r["end"] - r["start"]
        for o in self.op_records:
            if o["kind"] == RANGE:
                continue
            site = _site(self.strings[o["site"]]) if o["site"] >= 0 else "(no Python site)"
            s = sites[site]
            s["ops"] += 1
            s["launch_ns"] += o["t_end"] - o["t_start"] - o["compile_ns"]
            s["device_ns"] += device.get(o["seq"], 0)
        if self.python is not None:
            sites_ns = getattr(self.python, "sites_ns", None)
            if sites_ns:
                for site, ns in sites_ns.items():
                    sites[_site(site)]["sampled_ns"] += int(ns)
            else:
                per = self.python.interval * 1e9
                for site, count in self.python.sites.items():
                    sites[_site(site)]["sampled_ns"] += int(count * per)
        return dict(sites)

    def site_table(self, sort_by="sampled", row_limit=15):
        rows = list(self.site_stats().items())
        key = {"sampled": "sampled_ns", "device": "device_ns", "launch": "launch_ns"}[sort_by]
        if sort_by == "sampled" and self.python is None:
            key = "device_ns" if self.device is not None else "launch_ns"
        rows.sort(key=lambda kv: -kv[1][key])
        header = "%12s %12s %12s %6s  %s" % ("sampled us", "launch us", "device us", "ops", "Python call site")
        lines = [header, "-" * len(header)]
        for site, s in rows[:row_limit]:
            lines.append("%12s %12s %12s %6d  %s" % (
                _us(s["sampled_ns"]) if self.python is not None else "n/a", _us(s["launch_ns"]),
                _us(s["device_ns"]) if self.device is not None else "n/a", s["ops"], _short_left(site, 90)))
        return "\n".join(lines)

    def summary(self, row_limit=12):
        h = self.host
        wall = float(self.wall_ns) or 1.0
        lines = ["jt.profile: %s wall, %d executor batches, %d operators launched%s" % (
            _ms(self.wall_ns), h["batches"], h["operators"],
            ", %d steps" % len(self.steps) if self.steps else "")]
        if self.truncated:
            lines.append("  WARNING: the trace hit its record limit; later records are missing")
        if self.dropped_device_records:
            lines.append("  WARNING: CUPTI dropped %d device activity records" % self.dropped_device_records)
        lines.append("Host")
        for key, label in (("python_and_graph_build", "Python + graph construction"),
                           ("executor_planning", "executor planning"),
                           ("executor_compile", "JIT compile / kernel lookup"),
                           ("operator_launch", "operator launch"),
                           ("device_wait", "waiting on device"),
                           ("graph_launch", "device graph launch")):
            lines.append("  %-28s %12s %5.1f%%" % (label, _ms(h[key]), 100 * h[key] / wall))
        if h["operators"]:
            lines.append("  (launch: %.1f us per operator, of which allocation %.1f us)" % (
                h["operator_launch"] / 1e3 / h["operators"], h["operator_alloc"] / 1e3 / h["operators"]))
        lines.append("Device")
        if self.device is None:
            lines.append("  unavailable: %s" % self.device_note)
        else:
            d = self.device
            copy_extra = ""
            if d.get("copy_bytes", 0) > 0 and d.get("copy_bandwidth_gb_s", 0.0) > 0:
                copy_extra = " (%s, %.1f GB/s)" % (_fmt_bytes(d["copy_bytes"]), d["copy_bandwidth_gb_s"])
            lines.append("  busy %s (%.1f%% of wall), kernels %s in %d launches, copies/memsets %s in %d%s" % (
                _ms(d["busy"]), 100 * d["utilization"], _ms(d["kernel"]), d["kernels"],
                _ms(d["copy"]), d["copies"], copy_extra))
            if d["kernel"] + d["copy"]:
                ver_note = ("  [CUPTI API %d]" % d["cupti_version"]) if d.get("cupti_version") else ""
                lines.append("  attributed to operators: %.1f%%%s" % (
                    100.0 * d["attributed"] / (d["kernel"] + d["copy"]), ver_note))
        verdict, why = self.bound
        lines.append("Verdict: %s (%s)" % (verdict, why))
        diags = self.diagnostics
        if diags:
            lines.append("Diagnostics")
            for item in diags:
                lines.append("  - %s" % item)
        steps = self.step_stats()
        if len(steps) >= 2:
            walls = sorted(s["wall_ns"] for s in steps)
            mid = walls[len(walls) // 2]
            step_line = "Steps (%d): wall min %s / median %s / max %s" % (
                len(steps), _ms(walls[0]), _ms(mid), _ms(walls[-1]))
            if self.device is not None:
                busys = sorted(s["device_busy_ns"] for s in steps if s["device_busy_ns"] is not None)
                if busys:
                    step_line += "; device busy median %s" % _ms(busys[len(busys) // 2])
            if steps[0]["compile_ns"] > 0 and steps[0]["wall_ns"] > 0 and steps[0]["compile_ns"] > 0.2 * steps[0]["wall_ns"]:
                step_line += " (step 0 includes %s JIT compile)" % _ms(steps[0]["compile_ns"])
            lines.append(step_line)
        r = self.replay
        if r["graph_launches"] or r["sources"]:
            lines.append("Replay: %d device-graph launches in the region" % r["graph_launches"])
            for name, delta, refused in r["sources"]:
                lines.append("  %s: %s%s" % (name, delta, "; refused: %s" % refused if refused else ""))
        lines.append("")
        lines.append(self.table(row_limit=row_limit))
        if self.device is not None:
            lines.append("")
            lines.append(self.kernel_table(row_limit=min(row_limit, 10)))
        ranges = self.range_stats()
        if ranges:
            lines.append("")
            lines.append(self.range_table(row_limit=min(row_limit, 10)))
        lines.append("")
        lines.append(self.site_table(row_limit=min(row_limit, 10)))
        if self.python is not None and self.api_stats():
            lines.append("")
            lines.append(self.api_table(row_limit=min(row_limit, 10)))
        if self.memory is not None:
            lines.append("")
            lines.append(self.memory.summary())
        return "\n".join(lines)

    __str__ = summary

    def export_chrome_trace(self, path):
        from ._trace import write_chrome_trace
        write_chrome_trace(self, path)
        return path
