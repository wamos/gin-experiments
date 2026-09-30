#!/usr/bin/env python3
"""Emit the A2 deliverables: a2_stage{1,2,3}.csv.

Concatenates every raw per-PE row from results/axisICM_mn5/<stamp>/ and appends
the discriminator columns the analysis keys on, so each deliverable is
self-contained (no need to know which stamp came from which job):

  a2_stage1.csv  stamp, rep, axis (a|b|p), active_qps, backend, engaged
  a2_stage2.csv  stamp, jobid, arm (rate|lat), cell (full|ctl2), ctx_per_nic,
                 nodes, pes_per_node, engaged
  a2_stage3.csv  as stage 2, plus series (A dense scan | B constant fan-out |
                 C wall reference) and rep, all at npes=128 / 4 PEs per node

`active_qps` is the stage-1 x-axis: axis a maps CTAs -> active QPs directly
(map-by-cta, RC = CTAs), axis b is warp-mapped so active = min(128, RC/PE),
axis p co-scales background CTAs. `ctx_per_nic` is the stage-2 x-axis,
RC_PER_PE x cycle_peers. `pes_per_node` is carried because the ~525 M msg/s
node wall binds any cell measured at 4 PEs/node, and cells at 1-2 PEs/node are
therefore not comparable to cells at 4.

`engaged` is the engagement check: the run selected the backend its tag asked for
(`backend`, since stage 1a sweeps both CPU-assisted backends deliberately),
validate_bad == 0, rcode == 0. Rows are kept with the flag rather than dropped
so the discard is auditable; every row in the current data set is engaged.
"""
import csv, os, sys

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results/axisICM_mn5")

S1_STAMPS = [("mn5s1", 1), ("mn5s1r2", 2), ("mn5s1r3", 3)]
S2_STAMPS = [("mn5s2d", "44359800"), ("mn5s2_44417529", "44417529"),
             ("mn5s2xl_44417530", "44417530"), ("mn5s2xl_44359937", "44359937")]
S3_STAMPS = [("mn5s3_44420710", "44420710")]

RAW = ["mode", "host", "transport", "bytes", "ctas", "threads", "iters", "msgs",
       "ms", "mmps", "gbps", "p50_ns", "p99_ns", "pe", "sm_mhz", "min_ns",
       "p10_ns", "p90_ns", "p999_ns", "max_ns", "mean_ns", "p50_first_ns",
       "bg_ctas", "bg_mmps", "tag", "handler", "validate_bad", "rcode"]


def backend(r):
    """The handler this row was *asked* for, from its tag. Stage 1a sweeps both
    CPU-assisted backends on purpose (`a_cpu_host_memory_*` is the host-mem
    series); everything else asks for gdrcopy."""
    return ("CPU_with_host_memory" if (r.get("tag") or "").startswith("a_cpu_host_memory")
            else "CPU_with_gdrcopy")


def engaged(r):
    """Engagement check: the run selected the backend it was asked for, the payload
    validated, and the harness returned 0."""
    return int(r.get("rcode") == "0"
               and r.get("validate_bad") in ("0", "na")
               and backend(r) in (r.get("handler") or ""))


def read(stamp, name):
    p = os.path.join(BASE, stamp, name + ".csv")
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return list(csv.DictReader(f))


def write(path, cols, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"{path}: {len(rows)} rows, {len(cols)} cols "
          f"({sum(1 for r in rows if not r['engaged'])} not engaged)")


def stage1():
    cols = RAW + ["rc_per_pe", "map_by", "stamp", "rep", "axis", "active_qps",
                  "backend", "engaged"]
    out = []
    for stamp, rep in S1_STAMPS:
        for axis, name in (("a", "axisICM_a"), ("b", "axisICM_b"),
                           ("p", "axisICM_p")):
            for r in read(stamp, name):
                rc = int(float(r["rc_per_pe"]))
                active = {"a": int(float(r["ctas"])),
                          "b": min(128, rc),
                          "p": int(float(r["bg_ctas"]))}[axis]
                out.append({**r, "stamp": stamp, "rep": rep, "axis": axis,
                            "active_qps": active, "backend": backend(r),
                            "engaged": engaged(r)})
    out.sort(key=lambda r: (r["axis"], r["backend"], r["active_qps"], r["rep"]))
    write(os.path.join(BASE, "a2_stage1.csv"), cols, out)


def stage2():
    cols = RAW + ["npes", "rc_per_pe", "cycle_peers", "stamp", "jobid", "arm",
                  "cell", "ctx_per_nic", "nodes", "pes_per_node", "engaged"]
    out = []
    for stamp, jobid in S2_STAMPS:
        for arm, name in (("rate", "axisICM_s2_rate"), ("lat", "axisICM_s2_lat")):
            rows = read(stamp, name)
            # nodes/PEs-per-node are properties of a (npes, RC, cycle) cell
            groups = {}
            for r in rows:
                groups.setdefault((r["npes"], r["rc_per_pe"], r["cycle_peers"]),
                                  []).append(r)
            for key, g in groups.items():
                npes, rc, cyc = (int(float(x)) for x in key)
                nodes = len(set(r["host"] for r in g))
                for r in g:
                    out.append({**r, "stamp": stamp, "jobid": jobid, "arm": arm,
                                "cell": "ctl2" if cyc == 2 and npes > 2 else "full",
                                "ctx_per_nic": rc * cyc, "nodes": nodes,
                                "pes_per_node": len(g) // nodes,
                                "engaged": engaged(r)})
    out.sort(key=lambda r: (r["arm"], int(r["rc_per_pe"]), int(r["npes"]),
                            r["ctx_per_nic"], r["stamp"], int(r["pe"])))
    write(os.path.join(BASE, "a2_stage2.csv"), cols, out)


def stage3():
    cols = RAW + ["npes", "rc_per_pe", "cycle_peers", "ctas_cfg", "series",
                  "rep", "stamp", "jobid", "arm", "ctx_per_nic", "nodes",
                  "pes_per_node", "engaged"]
    out = []
    for stamp, jobid in S3_STAMPS:
        for arm, name in (("rate", "axisICM_s3_rate"), ("lat", "axisICM_s3_lat")):
            rows = read(stamp, name)
            groups = {}  # a stage-3 tag is one (cell, rep) launch
            for r in rows:
                groups.setdefault(r["tag"], []).append(r)
            for tag, g in groups.items():
                nodes = len(set(r["host"] for r in g))
                for r in g:
                    rc = int(float(r["rc_per_pe"]))
                    cyc = int(float(r["cycle_peers"]))
                    out.append({**r, "stamp": stamp, "jobid": jobid, "arm": arm,
                                "ctx_per_nic": rc * cyc, "nodes": nodes,
                                "pes_per_node": len(g) // nodes,
                                "engaged": engaged(r)})
    out.sort(key=lambda r: (r["arm"], r["series"], r["ctx_per_nic"],
                            int(r["rep"]), int(r["pe"])))
    write(os.path.join(BASE, "a2_stage3.csv"), cols, out)


if __name__ == "__main__":
    if not os.path.isdir(BASE):
        sys.exit(f"missing {BASE}")
    stage1()
    stage2()
    stage3()
