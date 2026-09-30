#!/usr/bin/env python3
"""K4 packet counters and payload sweep: tables for results/knee_review/<stamp>/ (run_k4pkt_mn5.sh).

Reads k4_rate.csv (one row per driver PE per cell), hosts.txt (PE -> host)
and every ctr_<host>_<tag>_{pre,post}.txt snapshot, so receive-only NICs are
accounted like drivers. Per cell and host:
  msgs_out   = the host's posted messages (its rows' msgs; 0 for a non-driver)
  msgs_in    = sum over drivers whose ring covers the host of msgs_d / K
               (target arm: every driver's msgs if the host is the target)
  data_pkts  = msgs x ceil(bytes / 4096)            (active MTU 4096)
  acks_out   = xmit_pkts - data_pkts_out,  acks_in = rcv_pkts - data_pkts_in
  exp_bpm    = 40 + min(bytes, 4096) + sum over further packets (24 + chunk)
               (port_xmit_data counts LRH..ICRC, not the VCRC; ACKs are 28 B)
Engagement per row as in analyze_k1 (rcode, validate, handler, touched == active,
sum == expect + 24 collective posts per barrier partner).
Usage: venv/bin/python analyze_k4pkt.py <stamp> [<stamp>...]
"""
import csv, glob, math, os, sys
from collections import defaultdict
from analyze_k1 import load, fl, engaged, mean

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MTU = 4096
ACK_B = 28


def med(v):
    v = sorted(v)
    return v[len(v) // 2] if v else float("nan")


def npkts(b):
    return max(1, math.ceil(b / MTU))


def exp_bpm(b):
    n = npkts(b)
    first = 40 + min(b, MTU)
    rest = sum(24 + min(MTU, b - MTU * i) for i in range(1, n))
    return first + rest


def read_ctr(path):
    d = {}
    if not os.path.exists(path):
        return d
    for tok in open(path).read().split():      # one name=value per line (or per word, older stamps)
        if "=" in tok:
            k, v = tok.split("=", 1)
            if v.lstrip("-").isdigit():
                d[k] = int(v)
    return d


class Cell:
    """one (tag): rows, per-host counter deltas, geometry, per-host msgs in/out"""

    def __init__(self, tag, rows, hosts, outdir):
        self.tag, self.rows, self.hosts = tag, rows, hosts
        r0 = rows[0]
        self.arm, self.bytes = r0["arm"], int(r0["bytes"])
        self.A, self.K = int(r0["active"]), int(r0["peers"])
        self.D = int(r0["drivers"]); self.target = int(r0.get("target", -1) or -1)
        self.burst, self.rep = int(r0["burst"]), int(r0["rep"])
        self.npes = len(hosts)
        self.ms = max(fl(r["ms"]) for r in rows)
        self.rate = {int(r["pe"]): fl(r["mmps"]) for r in rows}
        self.gbps = {int(r["pe"]): fl(r["gbps"]) for r in rows}
        # the counters also see the bench's warm-up launch (--warmup, default 100
        # iters, not in the CSV's msgs): warmup = qpact_expect / threads - iters
        it = fl(r0["iters"]); thr = fl(r0["ctas"]) * fl(r0["threads"])
        ex = fl(r0.get("qpact_expect"))
        self.warmup = (ex / thr - it) if (ex == ex and thr and it) else 100.0
        self.wscale = (it + self.warmup) / it if it else 1.0
        self.msgs_out = defaultdict(float)
        for r in rows:
            self.msgs_out[int(r["pe"])] += fl(r["msgs"]) * self.wscale
        self.msgs_in = defaultdict(float)
        for d, m in self.msgs_out.items():
            if self.target >= 0:
                self.msgs_in[self.target] += m
            else:
                for j in range(1, self.K + 1):
                    self.msgs_in[(d + j) % self.npes] += m / self.K
        self.d = {}
        for pe, h in hosts.items():
            a = read_ctr(os.path.join(outdir, f"ctr_{h}_{tag}_pre.txt"))
            b = read_ctr(os.path.join(outdir, f"ctr_{h}_{tag}_post.txt"))
            if a and b:
                self.d[pe] = {k: b[k] - a[k] for k in a if k in b}

    def ctr(self, pe, name):
        return self.d.get(pe, {}).get(name, float("nan"))

    def per_host(self, pe):
        mo, mi = self.msgs_out.get(pe, 0.0), self.msgs_in.get(pe, 0.0)
        xb, rb = self.ctr(pe, "port_xmit_data") * 4, self.ctr(pe, "port_rcv_data") * 4
        xp, rp = self.ctr(pe, "port_xmit_packets"), self.ctr(pe, "port_rcv_packets")
        n = npkts(self.bytes)
        acks_out = xp - mo * n
        acks_in = rp - mi * n
        return dict(
            msgs_out=mo, msgs_in=mi, xmit_bytes=xb, rcv_bytes=rb, xmit_pkts=xp, rcv_pkts=rp,
            bpm_out=xb / mo if mo else float("nan"),
            bpm_in=rb / mi if mi else float("nan"),
            acks_out=acks_out, acks_in=acks_in,
            acks_per_in=acks_out / mi if mi else float("nan"),      # responder ACKs per message it received
            acks_per_out=acks_in / mo if mo else float("nan"),      # ACKs the requester got per message it sent
            pkts_per_msg=(xp + rp) / (mo + mi) if (mo + mi) else float("nan"),
            ack_bytes_out=xb - mo * exp_bpm(self.bytes),            # bytes beyond the data packets
            rx_write_per_in=self.ctr(pe, "rx_write_requests") / mi if mi else float("nan"),
            xmit_wait=self.ctr(pe, "port_xmit_wait"),
            xmit_wait_per_ms=self.ctr(pe, "port_xmit_wait") / self.ms if self.ms else float("nan"),
            oos=self.ctr(pe, "out_of_sequence"),
        )

    def responders(self):
        return [pe for pe in self.hosts if self.msgs_in.get(pe, 0) > 0]

    def drivers(self):
        return sorted(self.msgs_out)


def fmt(x, w=6, p=1):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return " " * (w - 2) + "na"
    return f"{x:{w}.{p}f}"


def load_hosts(outdir):
    hosts = {}
    p = os.path.join(outdir, "hosts.txt")
    if os.path.exists(p):
        for line in open(p):
            a = line.split()
            if len(a) == 2:
                hosts[int(a[0])] = a[1]
    return hosts


def main(stamps):
    for stamp in stamps:
        outdir = os.path.join(HERE, "results", "knee_review", stamp)
        rows = load(stamp)
        hosts = load_hosts(outdir)
        if not hosts:  # fall back to the rows' own host column
            for r in rows:
                if r["pe"] and r["host"]:
                    hosts[int(r["pe"])] = r["host"]
        print("=" * 100)
        print(f"=== {stamp}: {len(rows)} rows, {len(hosts)} hosts")
        def soft(r):
            """burst > 1 leaves a few QPs unvisited (each warp makes iters/burst
            visits); accept touched >= 98 % of active when that is the only complaint"""
            w = engaged(r)
            if w and int(r.get("burst") or 1) > 1 and all(x.startswith("touched=") for x in w):
                try:
                    if int(r["qpact_touched"]) >= 0.98 * int(r["active"]):
                        return []
                except ValueError:
                    pass
            return w
        bad = [(r["tag"], r["pe"], soft(r)) for r in rows if soft(r)]
        good = [r for r in rows if not soft(r)]
        print(f"    engaged {len(good)}, rejected {len(bad)}")
        for t, pe, w in bad:
            print(f"    !! {t} pe{pe}: {' '.join(w)}")
        errs = [r for r in good if r.get("err_delta") not in ("0", "", "na", None)]
        for r in errs:
            print(f"    !! error counters moved: {r['tag']} {r['host']} err_delta={r['err_delta']}")

        pf = [r for r in good if r["arm"] in ("pf_anchor", "pf_aq")]
        if pf:
            print("\n-- preflight (stage-1 ref 257.4; activeqp 1024:1 twin, k4_45816003: 241.6)")
            by = defaultdict(list)
            for r in pf:
                by[r["tag"]].append(fl(r["mmps"]))
            for t, v in by.items():
                print(f"   {t:<16} n={len(v)} min={min(v):.1f} med={med(v):.1f} max={max(v):.1f}")

        cells = {}
        for r in good:
            if r["mode"] == "activeqp" and r["arm"] not in ("pf_aq",):
                cells.setdefault(r["tag"], []).append(r)
        C = {t: Cell(t, rs, hosts, outdir) for t, rs in cells.items()}

        w0 = next(iter(C.values())).warmup if C else float("nan")
        print(f"\n   counters include the warm-up launch ({w0:.0f} iters per thread); messages below are scaled accordingly.")
        xw = [c.ctr(pe, "port_xmit_wait") for c in C.values() for pe in c.hosts]
        xw = [x for x in xw if x == x]
        raws = set()
        for c in C.values():
            for pe, h in hosts.items():
                v = read_ctr(os.path.join(outdir, f"ctr_{h}_{c.tag}_pre.txt")).get("port_xmit_wait")
                if v is not None:
                    raws.add(v)
        pegged = raws and raws == {4294967295}
        print(f"   port_xmit_wait delta over all cells and hosts: min {min(xw) if xw else 'na'} max {max(xw) if xw else 'na'}"
              + (" (raw value 4294967295 on every node: the 32-bit counter is saturated, no information)" if pegged else
                 f" (raw values span {min(raws) if raws else 'na'}..{max(raws) if raws else 'na'})"))
        rxw = [c.per_host(pe)["rx_write_per_in"] for c in C.values() for pe in c.responders()]
        rxw = [x for x in rxw if x == x]
        print(f"   hw_counters/rx_write_requests per received message: max {max(rxw) if rxw else 'na':.3f} over all NVSHMEM cells"
              " (the mlx5 per-port hw_counters do not see IBGDA's DEVX-created QPs; they count perftest's verbs QPs)")
        # ---- wire sanity: bytes per message out on every driver, vs expectation
        print("\n-- wire sanity: xmit bytes per own message on each driver (expected data-only value in brackets; > +10 % flagged)")
        flagged = set()
        for t, c in sorted(C.items()):
            e = exp_bpm(c.bytes)
            vals = []
            for pe in c.drivers():
                ph = c.per_host(pe)
                if not math.isnan(ph["bpm_out"]):
                    vals.append((pe, ph["bpm_out"], ph["acks_per_in"]))
                    if ph["bpm_out"] > 1.10 * e + ACK_B * max(0.0, ph["acks_per_in"] if not math.isnan(ph["acks_per_in"]) else 0):
                        flagged.add(t)
            if vals:
                worst = max(vals, key=lambda x: x[1])
                mark = " !!" if t in flagged else ""
                print(f"   {t:<28} bytes={c.bytes:<5} exp[{e:6.0f}] out/msg min={min(v[1] for v in vals):7.1f} max={worst[1]:7.1f} (pe{worst[0]}){mark}")

        def table_pkt(arm_uni, arm_all, sizes=None):
            """uni vs all at the same (A, K [, bytes]): rate, ACKs per received message, packets per message, xmit_wait"""
            grp = defaultdict(list)
            for t, c in C.items():
                if c.arm in (arm_uni, arm_all) and c.burst == 1 and c.target < 0 and (sizes is None or c.bytes in sizes):
                    grp[(c.bytes, c.A, c.K, c.arm)].append(c)
            keys = sorted({(b, A, K) for (b, A, K, _) in grp})
            print("   bytes active peers |   uni: PE0 rate  GB/s  acks/in(recv) pkts/msg  xwait/ms | all: med rate (min..max)  GB/s  acks/in  pkts/msg  xwait/ms | all/uni  n")
            out = {}
            for (b, A, K) in keys:
                u = grp.get((b, A, K, arm_uni), []); a = grp.get((b, A, K, arm_all), [])
                ur = med([c.rate.get(0, float("nan")) for c in u]) if u else float("nan")
                ug = med([c.gbps.get(0, float("nan")) for c in u]) if u else float("nan")
                # uni: the receivers' ACKs per received message (their xmit is only ACKs); xmit_wait on the sender
                u_acks = med([c.per_host(pe)["acks_per_in"] for c in u for pe in c.responders()]) if u else float("nan")
                u_ppm = med([c.per_host(0)["pkts_per_msg"] for c in u]) if u else float("nan")
                u_xw = med([c.per_host(0)["xmit_wait_per_ms"] for c in u]) if u else float("nan")
                ar = [med(list(c.rate.values())) for c in a]
                amin = min((min(c.rate.values()) for c in a), default=float("nan")); amax = max((max(c.rate.values()) for c in a), default=float("nan"))
                ag = med([med(list(c.gbps.values())) for c in a]) if a else float("nan")
                a_acks = med([c.per_host(pe)["acks_per_in"] for c in a for pe in c.hosts]) if a else float("nan")
                a_ppm = med([c.per_host(pe)["pkts_per_msg"] for c in a for pe in c.hosts]) if a else float("nan")
                a_xw = med([c.per_host(pe)["xmit_wait_per_ms"] for c in a for pe in c.hosts]) if a else float("nan")
                ratio = med(ar) / ur if (a and u and ur) else float("nan")
                out[(b, A, K)] = (ur, ug, med(ar) if ar else float("nan"), ag, ratio)
                print(f"   {b:>5} {A:>6} {K:>5} | {fmt(ur,9)} {fmt(ug,6,2)} {fmt(u_acks,9,3)} {fmt(u_ppm,8,3)} {fmt(u_xw,9,0)} | "
                      f"{fmt(med(ar) if ar else float('nan'),8)} ({fmt(amin,5)}..{fmt(amax,5)}) {fmt(ag,6,2)} {fmt(a_acks,7,3)} {fmt(a_ppm,8,3)} {fmt(a_xw,9,0)} | {fmt(ratio,7,2)} {len(u)}+{len(a)}")
            return out

        print("\n-- pkt: 8 B, uni vs all (medians over passes; acks/in = responder ACK packets per message received;")
        print("   pkts/msg = (xmit+rcv packets)/(msgs out+in) on the port; xwait/ms = port_xmit_wait ticks per ms of cell)")
        table_pkt("uni", "all", sizes={8})

        # per-host detail of the all arm at 8 B: who ACKs how much, who waits
        print("\n-- all arm, 8 B, per host: rate / acks per received msg / xmit_wait per ms / out_of_sequence (pass 1)")
        for t, c in sorted(C.items(), key=lambda kv: (kv[1].A, kv[1].K, kv[1].rep)):
            if c.arm != "all" or c.bytes != 8 or c.burst != 1 or c.rep != 1:
                continue
            parts = []
            for pe in sorted(c.hosts):
                ph = c.per_host(pe)
                parts.append(f"pe{pe} {fmt(c.rate.get(pe),5)}/{fmt(ph['acks_per_in'],5,3)}/{fmt(ph['xmit_wait_per_ms'],6,0)}/{fmt(ph['oos'],3,0)}")
            print(f"   {c.A:>5}:{c.K}  " + "  ".join(parts))

        print("\n-- pay: payload sweep, uni vs all (GB/s = goodput; 8 B rows are the pkt cells at the same set)")
        pay = table_pkt("uni", "all")
        sets = sorted({(A, K) for (_, A, K) in pay})
        sizes = sorted({b for (b, _, _) in pay})
        if sets and sizes:
            print("\n   all/uni ratio by size and set:")
            print("   bytes  " + " ".join(f"{A:>6}:{K}" for (A, K) in sets))
            for b in sizes:
                print(f"   {b:>5}  " + " ".join(fmt(pay.get((b, A, K), (0, 0, 0, 0, float('nan')))[4], 8, 2) for (A, K) in sets))
            print("   all-arm goodput, median PE, GB/s:")
            print("   bytes  " + " ".join(f"{A:>6}:{K}" for (A, K) in sets))
            for b in sizes:
                print(f"   {b:>5}  " + " ".join(fmt(pay.get((b, A, K), (0, 0, 0, float('nan')))[3], 8, 2) for (A, K) in sets))

        bur = [c for c in C.values() if c.burst > 1]
        if bur:
            print("\n-- burst: --qp-burst B in the all arm (each warp keeps one QP for B visits) against burst 1 and uni")
            print("   active peers burst |  all med rate (min..max)  acks/in  | burst-1 all  |  uni  | ratio to uni")
            grp = defaultdict(list)
            for c in bur:
                grp[(c.arm, c.A, c.K, c.burst)].append(c)
            for (arm, A, K, B), cs in sorted(grp.items()):
                r = med([med(list(c.rate.values())) for c in cs])
                mn = min(min(c.rate.values()) for c in cs); mx = max(max(c.rate.values()) for c in cs)
                acks = med([c.per_host(pe)["acks_per_in"] for c in cs for pe in c.responders()])
                b1 = med([med(list(c.rate.values())) for c in C.values() if c.arm == "all" and c.A == A and c.K == K and c.burst == 1 and c.bytes == 8])
                un = med([c.rate.get(0, float("nan")) for c in C.values() if c.arm == "uni" and c.A == A and c.K == K and c.burst == 1 and c.bytes == 8])
                print(f"   {A:>6} {K:>5} {B:>5} {arm:>4} | {fmt(r,8)} ({fmt(mn,5)}..{fmt(mx,5)}) {fmt(acks,8,3)} | {fmt(b1,10)} | {fmt(un,5)} | {fmt(r/un if un else float('nan'),6,2)}")

        tg = [c for c in C.values() if c.target >= 0]
        if tg:
            print("\n-- target: D drivers x A QPs -> one receive-only PE (serves D x A responder QPs, sends nothing); uni 1024:1 = 241.6 in k4")
            print("   drivers  served | sender rates min/med/max | target acks/in  rx_write/in  xwait/ms | senders' xwait/ms")
            grp = defaultdict(list)
            for c in tg:
                grp[(c.D, c.A)].append(c)
            for (D, A), cs in sorted(grp.items()):
                rates = [v for c in cs for v in c.rate.values()]
                R = cs[0].target
                ta = med([c.per_host(R)["acks_per_in"] for c in cs]); tw = med([c.per_host(R)["rx_write_per_in"] for c in cs])
                txw = med([c.per_host(R)["xmit_wait_per_ms"] for c in cs])
                sxw = med([c.per_host(pe)["xmit_wait_per_ms"] for c in cs for pe in c.drivers()])
                print(f"   {D:>7} {D*A:>7} | {fmt(min(rates),6)} {fmt(med(rates),6)} {fmt(max(rates),6)}    | {fmt(ta,9,3)} {fmt(tw,12,3)} {fmt(txw,9,0)} | {fmt(sxw,9,0)}")

        hf = [c for c in C.values() if c.arm == "half"]
        if hf:
            print("\n-- half (drivers 0-3 over 4 successors): PE0 sends only to busy receivers, PE3 serves 3 and sends to receive-only PEs 4-7")
            print("   active | per PE: rate / acks per received msg / xmit_wait per ms")
            for c in sorted(hf, key=lambda c: c.A):
                parts = []
                for pe in sorted(c.hosts):
                    ph = c.per_host(pe)
                    parts.append(f"pe{pe} {fmt(c.rate.get(pe, float('nan')),5)}/{fmt(ph['acks_per_in'],5,3)}/{fmt(ph['xmit_wait_per_ms'],5,0)}")
                print(f"   {c.A:>6} | " + "  ".join(parts))

        pq = os.path.join(outdir, "pfq.csv")
        if os.path.exists(pq):
            prow = list(csv.DictReader(open(pq)))
            if prow:
                print("\n-- pfq: ib_write_bw -s 8 -q N -D 4, client -> server (bidir -b: both send); perftest's own rate, port packets on the server")
                print("   qps bidir |   Mpps  Gb/s | server rcv pkts  server xmit pkts | err")
                for r in prow:
                    mp = fl(r["mpps"]); q = int(r["qps"]); b = r["bidir"]
                    print(f"   {q:>4} {b:>5} | {fmt(mp,6,2)} {fmt(fl(r['bw_avg_gbps']),5,2)} | {fmt(fl(r['s_rcv_pkts']),15,0)} {fmt(fl(r['s_xmit_pkts']),17,0)} | {r['err_delta']}")

        if flagged:
            print("\n   flagged (bytes per message beyond data + ACKs by > 10 %): " + " ".join(sorted(flagged)))


if __name__ == "__main__":
    main(sys.argv[1:])
