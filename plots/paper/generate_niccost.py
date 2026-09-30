"""NIC cost: traffic role, reuse, payload, and transport on P-H100.

Read-only inputs under results/. Writes the paper's
fig14_icm_knee.{pdf,png,csv}; the CSV records every plotted pass and source tag.
Does not use the runner's duplicated per-rank phase/QP diagnostics. Raw QP
engagement was audited separately.
Run with the experiments venv and its GCC runtime on LD_LIBRARY_PATH.
"""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean, median
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent.parent
RESULTS = EXPERIMENTS / "results"
OUT = EXPERIMENTS / "figures" / "paper"
sys.path.insert(0, str(EXPERIMENTS / "plots"))
import figstyle as fs

PKT = "k4pktpay_45825969"
BIG = "k4big_45829667"
BIG2 = "k4big2_45829667"
PAY = "k4pktpay_45828303"
SWEEP = "rcsweep_45383707"


def rows(stamp, family="knee_review", filename="k4_rate.csv"):
    with (RESULTS / family / stamp / filename).open() as f:
        data = list(csv.reader(f))
    header = data.pop(0)
    result = []
    for row in data:
        if family == "knee_review" and len(row) == len(header) - 5:
            row = row[:24] + [""] * 5 + row[24:]
        assert len(row) == len(header), (stamp, len(row), len(header))
        r = dict(zip(header, row))
        if r["mode"] not in ("activeqp", "msgrate"):
            continue
        if r["rcode"] != "0" or r["validate_bad"] != "0":
            continue
        assert r["handler"] == "CPU_with_gdrcopy", (stamp, r["tag"])
        assert abs(float(r["msgs"]) / (float(r["ms"]) * 1000)
                   - float(r["mmps"])) < 0.02
        r["stamp"] = stamp
        result.append(r)
    return result


def active_cells(data):
    cells = defaultdict(list)
    for r in data:
        if r["mode"] == "activeqp" and r["arm"] in ("uni", "all", "target"):
            cells[(r["stamp"], r["tag"])].append(r)
    out = []
    for (stamp, tag), rs in cells.items():
        r = rs[0]
        d = {k: int(r[k]) for k in
             ("active", "peers", "drivers", "bytes", "burst", "rep", "warp")}
        expected = 8 if d["drivers"] == 0 else d["drivers"]
        assert len(rs) == expected and len({r["pe"] for r in rs}) == expected
        assert d["warp"] == 1
        # Receiver aggregate uses one common duration (slowest sender),
        # rather than adding rates measured over unequal durations.
        rate = (sum(float(r["msgs"]) for r in rs)
                / (max(float(r["ms"]) for r in rs) * 1000)
                if r["arm"] == "target"
                else median(float(r["mmps"]) for r in rs))
        out.append(dict(d, arm=r["arm"], stamp=stamp, tag=tag, rate=rate))
    return out


def main():
    cells = active_cells([r for st in (PKT, BIG, BIG2, PAY) for r in rows(st)])
    plotted = []

    def record(panel, series, x, y, c, reference=""):
        plotted.append(dict(panel=panel, series=series, x=x, value=y,
                            stamp=c["stamp"], tag=c["tag"], rep=c["rep"],
                            reference_tag=reference))

    def select(panel, series, pred, xkey, goodput=False):
        for c in cells:
            if pred(c):
                x = xkey(c)
                y = c["rate"] * c["bytes"] / 1000 if goodput else c["rate"]
                record(panel, series, x, y, c)

    for arm, label in (("uni", "Send only"), ("all", "Send + receive")):
        select("a", label,
               lambda c, arm=arm: c["arm"] == arm and c["peers"] == 4
               and c["bytes"] == 8 and c["burst"] == 1
               and c["stamp"] in (PKT, BIG2), lambda c: c["active"])
    for drivers in (4, 7):
        select("a", f"Receive only ({drivers} senders)",
               lambda c, drivers=drivers: c["arm"] == "target"
               and c["drivers"] == drivers and c["stamp"] in (PKT, BIG, BIG2),
               lambda c: c["active"] * c["drivers"])
    select("a", "Send + receive, long reuse",
           lambda c: c["stamp"] == PKT and c["arm"] == "all"
           and c["bytes"] == 8 and c["burst"] == 256,
           lambda c: c["active"])

    for arm, label in (("uni", "Send only"), ("all", "Send + receive")):
        select("b", label,
               lambda c, arm=arm: c["arm"] == arm and c["active"] == 4096
               and c["peers"] == 4 and c["burst"] == 1 and c["bytes"] <= 4096
               and ((c["stamp"] == PKT and c["bytes"] <= 1024)
                    or (c["stamp"] == PAY and c["bytes"] in (2048, 4096))),
               lambda c: c["bytes"], goodput=True)

    # Matched two-peer controls at each queue count, transport, and pass.
    # Mean over ranks represents aggregate node throughput / NIC count.
    sweep = defaultdict(list)
    for r in rows(SWEEP, "knee", "knee_rate.csv"):
        if r["arm"] not in ("base", "base_b1", "dc_b1", "hostmem"):
            continue
        level = int(r["rc_per_pe"]) or int(r["ctas_cfg"])
        if r["arm"] == "dc_b1":
            assert r["dci_line"] == f"{level}dci_shared0_excl{level}"
        if r["arm"] == "hostmem":
            assert r["nicbuf"] == "host"
        sweep[(r["arm"], level, int(r["cycle_peers"]), r["rep"])].append(r)
    labels = {"base": "RC, per-op cycling", "base_b1": "RC, 256-write bursts",
              "dc_b1": "DC, 256-write bursts", "hostmem": "RC, host queues"}
    for (arm, level, peers, rep), rs in sorted(sweep.items()):
        if peers != 31:
            continue
        ctrl = sweep[(arm, level, 2, rep)]
        assert len(rs) == 32 and len(ctrl) == 32
        ratio = mean(float(r["mmps"]) for r in rs) / mean(float(r["mmps"]) for r in ctrl)
        record("c", labels[arm], level * peers, ratio, rs[0], ctrl[0]["tag"])

    # Restore the dense 128-PE sweep that localizes the all-to-all onset.
    # Its archived fit uses means across passes, independently of the plot's
    # median/range summaries. This is a workload breakpoint, not cache size.
    dense = defaultdict(list)
    path = RESULTS / "axisICM_mn5" / "a2_stage3.csv"
    with path.open() as f:
        for r in csv.DictReader(f):
            if r["arm"] == "rate" and r["series"] in ("A", "C"):
                assert r["engaged"] == "1" and r["validate_bad"] == "0"
                assert r["rcode"] == "0" and r["handler"] == "CPU_with_gdrcopy"
                dense[(r["series"], int(r["ctx_per_nic"]), r["rep"])].append(r)
    fit_points = defaultdict(list)
    for (series, count, rep), rs in sorted(dense.items()):
        assert len(rs) == 128 and len({r["pe"] for r in rs}) == 128
        if series != "A":
            continue
        ctrl = dense[("C", 32, rep)]
        rate = mean(float(r["mmps"]) for r in rs)
        fit_points[count].append(rate)
        record("c", "RC, dense 128-PE sweep", count,
               rate / mean(float(r["mmps"]) for r in ctrl), rs[0], ctrl[0]["tag"])
    sys.path.insert(0, str(EXPERIMENTS / "analysis"))
    from analyze_icm_s3 import fit_break
    breakpoint, _, _, _ = fit_break([(x, mean(v)) for x, v in sorted(fit_points.items())])
    assert breakpoint == 1344, breakpoint

    def draw(ax, panel, series, color, marker, style="-", label=None):
        # Series are traffic roles and transports, not implementations,
        # so they take the Figure 1 colors (fs.COND).
        points = defaultdict(list)
        for r in plotted:
            if r["panel"] == panel and r["series"] == series:
                points[r["x"]].append(r["value"])
        assert points, (panel, series)
        xs = sorted(points)
        ys = np.array([median(points[x]) for x in xs])
        lo = np.array([min(points[x]) for x in xs])
        hi = np.array([max(points[x]) for x in xs])
        ax.plot(xs, ys, color=color, ls=style, label=label or series,
                marker=marker, mec=color, mfc=color)
        ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], fmt="none", color=color,
                    lw=0.5, capsize=1.3, capthick=0.5)
        for x, y in zip(xs, ys):
            if len(points[x]) == 1:  # single pass: hollow marker
                ax.plot(x, y, marker=marker, ls="none", color=color, mec=color,
                        mfc="white", zorder=3)
        return points

    fs.setup()
    blue, terra, teal, purple, slate = fs.COND
    # Panel (b) of the earlier three-panel figure (goodput against payload at
    # 4,096 QPs) is stated in the text; its values stay in the CSV.
    # Panel (b)'s curves overlap; give it the wider slot and narrow (a),
    # whose lines are flat over most of the x range.
    fig, (ax, cx) = plt.subplots(1, 2, figsize=(fs.W2, 1.95),
                                 gridspec_kw={"width_ratios": [0.9, 1.35]})
    pts_send = draw(ax, "a", "Send only", blue, "o", "-", "Send only (port ceiling)")
    pts_both = draw(ax, "a", "Send + receive", terra, "s", "-", "Send+recv")
    draw(ax, "a", "Send + receive, long reuse", terra, "^", fs.DASHED,
         "Send+recv, long reuse")
    draw(ax, "a", "Receive only (4 senders)", teal, "D", "-",
         "Recv only (4 senders)")
    # No legend box fits the narrowed panel without covering a curve;
    # direct-label each series in its own clear pocket.
    for x, y, s, c, ha in [
        (1550, 226, "Send only (port ceiling)", blue, "left"),
        (30000, 160, "Receive only\n(4 senders)", teal, "center"),
        (4600, 124, "Send+receive, long reuse", terra, "left"),
        (5000, 92, "Send+receive", terra, "left"),
    ]:
        ax.text(x, y, s, color=c, fontsize=6, ha=ha, va="center")
    # The seven-sender receive-only points stay in the CSV; the text quotes them.
    ceiling = median(pts_send[1024])
    fan_in = median(pts_both[1024])
    ax.annotate("", (1024, fan_in + 4), (1024, ceiling - 4),
                arrowprops=dict(arrowstyle="<->", lw=0.6, color=fs.INK2,
                                shrinkA=0, shrinkB=0))
    ax.annotate("simultaneous send/receive", (1024, (fan_in + ceiling) / 2),
                xytext=(5, 0), textcoords="offset points", fontsize=6,
                color=fs.INK2, va="center")
    ax.annotate("larger active set", (4096, median(pts_both[4096])),
                xytext=(1400, 52), fontsize=6, color=fs.INK2,
                arrowprops=dict(arrowstyle="->", lw=0.6, color=fs.INK2))
    ax.set_xscale("log", base=2)
    ax.set_xticks([1024, 4096, 16384], ["1k", "4k", "16k"])
    ax.set_xlim(850, 45000)
    ax.set_ylim(0, 280)
    ax.set_yticks([0, 100, 200])
    ax.set_ylabel("Message rate (M msg/s)")
    ax.set_xlabel("Active QPs per NIC per direction")
    fig.subplots_adjust(left=.07, right=.985, bottom=.2, top=.9, wspace=.2)
    fs.tag(ax, "(a)")

    draw(cx, "c", labels["base"], blue, "o")
    draw(cx, "c", labels["base_b1"], teal, "^", fs.DASHED)
    draw(cx, "c", labels["dc_b1"], purple, "s", fs.DASHED)
    draw(cx, "c", labels["hostmem"], terra, "D", fs.DOTTED)
    draw(cx, "c", "RC, dense 128-PE sweep", slate, "v", "-")
    cx.annotate("Dense-sweep fit: 1.35k", (breakpoint, 1.0),
                xytext=(0.60, 0.97), textcoords="axes fraction", va="top",
                fontsize=6, color=fs.INK2,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=fs.INK2))
    cx.set_xscale("log", base=2)
    cx.set_xticks([496, 992, 1984, 3968], ["0.5k", "1k", "2k", "4k"])
    cx.set_ylim(0, 1.27)
    cx.set_yticks([0, 0.5, 1])
    cx.set_ylabel("Normalized rate")
    cx.set_xlabel("RC QPs or DCI--peer pairs per NIC")
    fs.tag(cx, "(b)")
    cx.legend(loc="lower left", ncol=1, handlelength=2.2)
    for a in (ax, cx):
        a.xaxis.set_minor_locator(NullLocator())
    OUT.mkdir(exist_ok=True)
    fs.save(fig, "fig14_icm_knee", OUT)
    with (OUT / "fig14_icm_knee.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(plotted[0]))
        writer.writeheader()
        writer.writerows(plotted)
    print(f"Wrote fig14_icm_knee.pdf/.png/.csv ({len(plotted)} pass values)")


if __name__ == "__main__":
    main()
